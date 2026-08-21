from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .dcce import DCCEEncoder, TimeMLP
from .normalization import Branch


class CrossDomainDiffusionModel(nn.Module):
    """Cross-domain diffusion model with DCCE-based image conditioning."""

    def __init__(
        self,
        segmentation_decoder: nn.Module,
        diffusion_backbone: nn.Module,
        image_channels: int = 1,
        mask_channels: int = 1,
        filters: Sequence[int] = (32, 64, 128, 256, 512),
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        self.mask_channels = mask_channels
        self.time_mlp = TimeMLP(time_dim)
        self.condition_encoder = DCCEEncoder(image_channels, filters, time_dim)
        self.segmentation_decoder = segmentation_decoder
        self.diffusion_backbone = diffusion_backbone

    def encode_condition(
        self, image: Tensor, timesteps: Tensor, branch: Branch
    ) -> tuple[list[Tensor], Tensor]:
        time_embedding = self.time_mlp(timesteps)
        return self.condition_encoder(image, time_embedding, branch), time_embedding

    def forward_segmentation(
        self,
        image: Tensor,
        timesteps: Tensor,
        branch: Branch,
        return_contrast_feature: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        features, time_embedding = self.encode_condition(image, timesteps, branch)
        logits = self.segmentation_decoder(features, time_embedding, branch)
        if return_contrast_feature:
            return logits, features[-1]
        return logits

    def forward_diffusion(
        self,
        noisy_mask: Tensor,
        timesteps: Tensor,
        condition_image: Tensor,
        branch: Branch,
    ) -> Tensor:
        features, time_embedding = self.encode_condition(condition_image, timesteps, branch)
        return self.diffusion_backbone(noisy_mask, features[-1], time_embedding)

    def target_prediction(self, image: Tensor) -> Tensor:
        timesteps = torch.zeros(image.shape[0], device=image.device, dtype=torch.long)
        return self.forward_segmentation(image, timesteps, "beta")
