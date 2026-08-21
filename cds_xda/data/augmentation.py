import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _match_empirical_distribution(source: Tensor, reference: Tensor) -> Tensor:
    _, inverse, source_counts = torch.unique(
        source.flatten(), sorted=True, return_inverse=True, return_counts=True
    )
    reference_values, reference_counts = torch.unique(reference.flatten(), sorted=True, return_counts=True)
    source_quantiles = (
        source_counts.cumsum(0) - 0.5 * source_counts
    ) / source_counts.sum()
    reference_quantiles = (
        reference_counts.cumsum(0) - 0.5 * reference_counts
    ) / reference_counts.sum()
    right = torch.searchsorted(reference_quantiles, source_quantiles).clamp_max(reference_values.numel() - 1)
    left = (right - 1).clamp_min(0)
    lower_quantile = reference_quantiles[left]
    upper_quantile = reference_quantiles[right]
    weight = (source_quantiles - lower_quantile) / (upper_quantile - lower_quantile).clamp_min(1e-8)
    mapped = torch.lerp(reference_values[left], reference_values[right], weight.clamp(0.0, 1.0))
    return mapped[inverse].reshape_as(source)


@torch.no_grad()
def histogram_match(source: Tensor, reference: Tensor) -> Tensor:
    if source.shape != reference.shape:
        raise ValueError("source and reference must have equal shapes")
    output = torch.empty_like(source)
    for batch_index in range(source.shape[0]):
        for channel in range(source.shape[1]):
            output[batch_index, channel] = _match_empirical_distribution(
                source[batch_index, channel], reference[batch_index, channel]
            )
    return output


def _anisotropic_kernel(
    variance_x: float,
    variance_y: float,
    theta: float,
    size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    coordinates = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    cosine, sine = math.cos(theta), math.sin(theta)
    x_rotated = cosine * xx + sine * yy
    y_rotated = -sine * xx + cosine * yy
    kernel = torch.exp(
        -0.5 * (x_rotated.square() / variance_x + y_rotated.square() / variance_y)
    )
    return kernel / kernel.sum().clamp_min(torch.finfo(dtype).eps)


def anisotropic_gaussian_blur(image: Tensor, kernel_size: int = 5) -> Tensor:
    variance_x = float(torch.empty(()).uniform_(1.0, 3.0))
    variance_y = float(torch.empty(()).uniform_(1.0, 3.0))
    theta = float(torch.empty(()).uniform_(0.0, 2.0 * math.pi))
    kernel = _anisotropic_kernel(
        variance_x,
        variance_y,
        theta,
        kernel_size,
        image.device,
        image.dtype,
    )
    weight = kernel[None, None].repeat(image.shape[1], 1, 1, 1)
    return F.conv2d(image, weight, padding=kernel_size // 2, groups=image.shape[1])


def _elastic_grid(image: Tensor, scale: float, base_amplitude: float) -> Tensor:
    batch, _, height, width = image.shape
    noise = torch.randn(batch, 2, height, width, device=image.device, dtype=image.dtype)
    for _ in range(3):
        noise = F.avg_pool2d(noise, kernel_size=9, stride=1, padding=4)
    noise = noise / noise.square().mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    y = torch.linspace(-1.0, 1.0, height, device=image.device, dtype=image.dtype)
    x = torch.linspace(-1.0, 1.0, width, device=image.device, dtype=image.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    base = torch.stack((xx, yy), dim=-1)[None].expand(batch, -1, -1, -1)
    displacement = noise.permute(0, 2, 3, 1) * base_amplitude * scale
    return (base + displacement).clamp(-1.0, 1.0)


class RandomStreamingAugmentation:
    """Online UDA augmentation with histogram matching and four stochastic operators."""

    def __init__(
        self,
        optional_probability: float = 0.5,
        noise_std: float = 0.03,
        elastic_base_amplitude: float = 0.04,
    ) -> None:
        self.optional_probability = optional_probability
        self.noise_std = noise_std
        self.elastic_base_amplitude = elastic_base_amplitude

    def __call__(
        self,
        source_image: Tensor,
        source_label: Tensor,
        target_style: Tensor,
    ) -> tuple[Tensor, Tensor]:
        image = histogram_match(source_image, target_style)
        label = source_label[:, None].float()
        images: list[Tensor] = []
        labels: list[Tensor] = []
        for index in range(image.shape[0]):
            sample = image[index : index + 1]
            sample_label = label[index : index + 1]
            if torch.rand(()) < self.optional_probability:
                dimensions = [-1] if torch.rand(()) < 0.5 else [-2]
                sample = torch.flip(sample, dimensions)
                sample_label = torch.flip(sample_label, dimensions)
            if torch.rand(()) < self.optional_probability:
                sample = sample + torch.randn_like(sample) * self.noise_std
            if torch.rand(()) < self.optional_probability:
                sample = anisotropic_gaussian_blur(sample)
            if torch.rand(()) < self.optional_probability:
                scale = float(torch.empty(()).uniform_(0.5, 1.2))
                grid = _elastic_grid(sample, scale, self.elastic_base_amplitude)
                sample = F.grid_sample(
                    sample,
                    grid,
                    mode="bicubic",
                    padding_mode="border",
                    align_corners=True,
                )
                sample_label = F.grid_sample(
                    sample_label,
                    grid,
                    mode="nearest",
                    padding_mode="border",
                    align_corners=True,
                )
            images.append(sample)
            labels.append(sample_label)
        return torch.cat(images), torch.cat(labels)[:, 0].long()
