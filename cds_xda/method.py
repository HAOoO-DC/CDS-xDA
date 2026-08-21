import torch
from torch import Tensor, nn

from .adaptation.pdmg import ProgressAwareDomainMixer
from .adaptation.plfc import PseudoLabelCache, pseudo_label_qualification
from .losses.cicfca import CICFCALoss
from .losses.ciica import ciica_consistency_loss, ciica_imitation_loss, segmentation_loss
from .models.diffusion import GaussianDiffusion
from .models.network import CrossDomainDiffusionModel
from .models.normalization import freeze_dbbn_running_stats
from .settings import MethodSettings
from .utils.schedules import epoch_adaptive_weight


class CDSXDA(nn.Module):
    """Joint objective corresponding to Eqs. (13)-(14)."""

    def __init__(
        self,
        network: CrossDomainDiffusionModel,
        settings: MethodSettings | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings or MethodSettings()
        self.network = network
        self.diffusion = GaussianDiffusion(
            timesteps=self.settings.timesteps,
            schedule=self.settings.beta_schedule,
            cosine_s=self.settings.cosine_s,
        )
        self.pdmg = ProgressAwareDomainMixer(
            start_epoch=self.settings.pdmg_start_epoch,
            end_epoch=self.settings.pdmg_end_epoch,
            maximum=self.settings.pdmg_p_max,
            overlap_threshold=self.settings.pdmg_overlap_threshold,
            neighborhood=self.settings.pdmg_neighborhood,
            block_size=self.settings.pdmg_block_size,
        )
        self.cicfca = CICFCALoss(
            self.settings.num_classes,
            max_samples=self.settings.feature_max_samples,
            temperature=self.settings.feature_temperature,
        )

    def _segmentation_outputs(
        self,
        source_image: Tensor,
        variable_image: Tensor,
        target_image: Tensor,
    ) -> dict[str, Tensor]:
        source_time = torch.zeros(source_image.shape[0], device=source_image.device, dtype=torch.long)
        variable_time = torch.zeros(variable_image.shape[0], device=variable_image.device, dtype=torch.long)
        target_time = torch.zeros(target_image.shape[0], device=target_image.device, dtype=torch.long)
        outputs = {
            "source_specified": self.network.forward_segmentation(source_image, source_time, "alpha"),
            "variable_specified": self.network.forward_segmentation(variable_image, variable_time, "beta"),
            "target_specified": self.network.forward_segmentation(target_image, target_time, "beta"),
        }
        with freeze_dbbn_running_stats():
            outputs.update(
                source_imitation=self.network.forward_segmentation(source_image, source_time, "beta"),
                variable_imitation=self.network.forward_segmentation(variable_image, variable_time, "alpha"),
                target_imitation=self.network.forward_segmentation(target_image, target_time, "alpha"),
            )
        return outputs

    def forward(
        self,
        source_image: Tensor,
        source_label: Tensor,
        variable_image: Tensor,
        variable_label: Tensor,
        target_image: Tensor,
        target_ids: list[str] | tuple[str, ...],
        cache: PseudoLabelCache | None,
        epoch: int,
    ) -> dict[str, Tensor]:
        outputs = self._segmentation_outputs(source_image, variable_image, target_image)
        loss_segmentation_source = segmentation_loss(outputs["source_specified"], source_label)
        loss_segmentation_variable = segmentation_loss(outputs["variable_specified"], variable_label)
        loss_imitation_variable = ciica_imitation_loss(
            outputs["variable_imitation"],
            outputs["variable_specified"],
        )
        loss_imitation_source = ciica_imitation_loss(
            outputs["source_imitation"],
            outputs["source_specified"],
        )
        loss_consistency = ciica_consistency_loss(
            outputs["target_specified"],
            outputs["target_imitation"],
            self.settings.consistency_mu,
        )

        specified_probability = outputs["target_specified"].softmax(dim=1)
        imitation_probability = outputs["target_imitation"].softmax(dim=1)
        if cache is None:
            average = 0.5 * (specified_probability + imitation_probability)
            target_pseudo = average.detach().argmax(dim=1)
            confidence, _, valid = pseudo_label_qualification(
                average.detach(),
                self.settings.pseudo_confidence_threshold,
            )
        else:
            target_pseudo, valid, confidence = cache.resolve_and_update(
                target_ids,
                target_image,
                specified_probability.detach(),
                imitation_probability.detach(),
            )

        loss_diffusion_source = self.diffusion.training_loss(
            self.network,
            source_image,
            source_label,
            "alpha",
        )
        loss_diffusion_variable = self.diffusion.training_loss(
            self.network,
            variable_image,
            variable_label,
            "beta",
        )
        loss_feature = outputs["source_specified"].sum() * 0.0
        loss_diffusion_hybrid = loss_feature
        hybrid_count = 0

        if epoch >= self.settings.pdmg_start_epoch and valid.any():
            indices = valid.nonzero(as_tuple=False)[:, 0]
            mixed = self.pdmg(
                source_image[indices],
                source_label[indices],
                variable_image[indices],
                variable_label[indices],
                target_image[indices],
                target_pseudo[indices],
                epoch,
            )
        else:
            mixed = None

        if mixed is not None:
            image_in = mixed.image_in
            label_in = mixed.label_in
            mask_in = mixed.mask_in
            image_out = mixed.image_out
            label_out = mixed.label_out
            mask_out = mixed.mask_out
            hybrid_time = torch.zeros(
                image_in.shape[0],
                device=target_image.device,
                dtype=torch.long,
            )
            _, feature_in = self.network.forward_segmentation(
                image_in,
                hybrid_time,
                "beta",
                return_contrast_feature=True,
            )
            _, feature_out = self.network.forward_segmentation(
                image_out,
                hybrid_time,
                "beta",
                return_contrast_feature=True,
            )
            loss_feature = self.cicfca(
                feature_in,
                label_in,
                mask_in,
                feature_out,
                label_out,
                mask_out,
            )
            loss_hybrid_in = self.diffusion.training_loss(
                self.network,
                image_in,
                label_in,
                "beta",
            )
            loss_hybrid_out = self.diffusion.training_loss(
                self.network,
                image_out,
                label_out,
                "beta",
            )
            loss_diffusion_hybrid = 0.5 * (loss_hybrid_in + loss_hybrid_out)
            hybrid_count = image_in.shape[0]

        if hybrid_count:
            loss_diffusion = (
                loss_diffusion_source + loss_diffusion_variable + loss_diffusion_hybrid
            ) / 3.0
        else:
            loss_diffusion = 0.5 * (loss_diffusion_source + loss_diffusion_variable)

        weight_imitation = epoch_adaptive_weight(
            epoch,
            self.settings.lambda_imitation_max,
            mu=self.settings.weight_mu,
            sigma=self.settings.weight_sigma,
        )
        weight_consistency = epoch_adaptive_weight(
            epoch,
            self.settings.lambda_consistency_max,
            mu=self.settings.weight_mu,
            sigma=self.settings.weight_sigma,
        )
        weight_feature = epoch_adaptive_weight(
            epoch,
            self.settings.lambda_feature_max,
            mu=self.settings.weight_mu,
            sigma=self.settings.weight_sigma,
        )
        loss_segmentation = loss_segmentation_source + loss_segmentation_variable
        loss_imitation = loss_imitation_source + loss_imitation_variable
        total = (
            loss_segmentation
            + loss_diffusion
            + weight_imitation * loss_imitation
            + weight_consistency * loss_consistency
            + weight_feature * loss_feature
        )
        return {
            "total": total,
            "segmentation": loss_segmentation,
            "diffusion": loss_diffusion,
            "imitation": loss_imitation,
            "consistency": loss_consistency,
            "feature": loss_feature,
            "pseudo_confidence": confidence.mean(),
            "pseudo_valid_fraction": valid.float().mean(),
            "weight_imitation": total.new_tensor(weight_imitation),
            "weight_consistency": total.new_tensor(weight_consistency),
            "weight_feature": total.new_tensor(weight_feature),
        }

    @torch.no_grad()
    def sample(self, target_image: Tensor, show_progress: bool = False) -> Tensor:
        return self.diffusion.sample(
            self.network,
            target_image,
            "beta",
            show_progress=show_progress,
        )

    @torch.no_grad()
    def segment(self, target_image: Tensor) -> Tensor:
        return self.network.target_prediction(target_image).softmax(dim=1)
