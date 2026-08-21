from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


def smooth_transition(
    epoch: int,
    start: int = 25,
    end: int = 275,
    maximum: float = 0.5,
) -> float:
    if epoch <= start:
        return 0.0
    if epoch > end:
        return maximum
    progress = max(0.0, min(1.0, (epoch - start) / (end - start)))
    return maximum * progress * progress * (3.0 - 2.0 * progress)


def _dilate(mask: Tensor, kernel_size: int) -> Tensor:
    return F.max_pool2d(mask.float(), kernel_size, stride=1, padding=kernel_size // 2) > 0


@dataclass
class PDMGOutput:
    image_in: Tensor
    label_in: Tensor
    image_out: Tensor
    label_out: Tensor
    mask_in: Tensor
    partner_domain: str

    @property
    def mask_out(self) -> Tensor:
        return 1.0 - self.mask_in

class ProgressAwareDomainMixer:
    """PDMG constructs complementary target-partner hybrid pairs."""

    def __init__(
        self,
        start_epoch: int = 25,
        end_epoch: int = 275,
        maximum: float = 0.5,
        overlap_threshold: int = 400,
        neighborhood: int = 5,
        block_size: int = 7,
    ) -> None:
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.maximum = maximum
        self.overlap_threshold = overlap_threshold
        self.neighborhood = neighborhood
        self.block_size = block_size

    def anatomy_aware_mask(self, partner_label: Tensor, target_label: Tensor, epoch: int) -> Tensor:
        partner_foreground = (partner_label > 0)[:, None]
        target_foreground = (target_label > 0)[:, None]
        intersection = partner_foreground & target_foreground
        sufficient = intersection.flatten(1).sum(1) >= self.overlap_threshold
        neighborhood = _dilate(partner_foreground, self.neighborhood) & _dilate(
            target_foreground, self.neighborhood
        )
        valid = torch.where(sufficient[:, None, None, None], intersection, neighborhood)
        probability = smooth_transition(epoch, self.start_epoch, self.end_epoch, self.maximum)
        selected = (torch.rand_like(valid.float()) < probability) & valid
        return _dilate(selected, self.block_size).float()

    def __call__(
        self,
        source_image: Tensor,
        source_label: Tensor,
        variable_image: Tensor,
        variable_label: Tensor,
        target_image: Tensor,
        target_pseudo_label: Tensor,
        epoch: int,
        partner: str | None = None,
    ) -> PDMGOutput:
        if partner not in {None, "source", "variable"}:
            raise ValueError("partner must be source, variable, or None")
        choose_variable = bool(torch.rand(()) >= 0.5) if partner is None else partner == "variable"
        if choose_variable:
            partner_image, partner_label, domain = variable_image, variable_label, "variable"
        else:
            partner_image, partner_label, domain = source_image, source_label, "source"
        mask = self.anatomy_aware_mask(partner_label, target_pseudo_label, epoch)
        inverse = 1.0 - mask
        image_in = mask * target_image + inverse * partner_image
        image_out = inverse * target_image + mask * partner_image
        mask_boolean = mask[:, 0].bool()
        label_in = torch.where(mask_boolean, target_pseudo_label, partner_label)
        label_out = torch.where(mask_boolean, partner_label, target_pseudo_label)
        return PDMGOutput(image_in, label_in, image_out, label_out, mask, domain)
