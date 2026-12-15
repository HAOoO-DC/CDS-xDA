import torch
import torch.nn.functional as F
from torch import Tensor, nn


def feature_distribution(features: Tensor, temperature: float = 1.0) -> Tensor:
    """P=Softmax(F/tau) for sampled real-valued feature vectors."""
    return (features / temperature).softmax(dim=-1)


def jensen_shannon_divergence(
    feature_a: Tensor,
    feature_b: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """JS between permutation-invariant class-conditional channel distributions."""
    probability_a = feature_distribution(feature_a, temperature).mean(dim=0)
    probability_b = feature_distribution(feature_b, temperature).mean(dim=0)
    midpoint = 0.5 * (probability_a + probability_b)
    eps = torch.finfo(probability_a.dtype).eps
    log_midpoint = midpoint.clamp_min(eps).log()
    kl_a = (probability_a * (probability_a.clamp_min(eps).log() - log_midpoint)).sum()
    kl_b = (probability_b * (probability_b.clamp_min(eps).log() - log_midpoint)).sum()
    return 0.5 * (kl_a + kl_b)


class CICFCALoss(nn.Module):
    """Eqs. (6)-(7) and (B.3): foreground Gibbs sampling and probability-space JS alignment."""

    def __init__(
        self,
        num_classes: int,
        max_samples: int = 256,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.num_classes = num_classes
        self.max_samples = max_samples
        self.temperature = temperature

    def _one_hybrid(self, feature: Tensor, label: Tensor, domain_mask: Tensor) -> Tensor:
        feature = F.interpolate(feature, size=label.shape[-2:], mode="bilinear", align_corners=False)
        feature = feature.permute(0, 2, 3, 1)
        first_domain = domain_mask[:, 0] > 0.5
        losses: list[Tensor] = []
        for batch_index in range(feature.shape[0]):
            for category in range(1, self.num_classes):
                category_mask = label[batch_index] == category
                first = feature[batch_index][first_domain[batch_index] & category_mask]
                second = feature[batch_index][~first_domain[batch_index] & category_mask]
                count = min(first.shape[0], second.shape[0], self.max_samples)
                if count == 0:
                    continue
                first_index = torch.randperm(first.shape[0], device=feature.device)[:count]
                second_index = torch.randperm(second.shape[0], device=feature.device)[:count]
                losses.append(
                    jensen_shannon_divergence(
                        first[first_index],
                        second[second_index],
                        self.temperature,
                    )
                )
        if not losses:
            return feature.sum() * 0.0
        return torch.stack(losses).mean()

    def forward(
        self,
        feature_in: Tensor,
        label_in: Tensor,
        mask_in: Tensor,
        feature_out: Tensor,
        label_out: Tensor,
        mask_out: Tensor,
    ) -> Tensor:
        loss_in = self._one_hybrid(feature_in, label_in, mask_in)
        loss_out = self._one_hybrid(feature_out, label_out, mask_out)
        return 0.5 * loss_in + 0.5 * loss_out
