import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .normalization import Branch, DualBatchNorm2d


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: Tensor) -> Tensor:
        half = self.dim // 2
        exponent = -math.log(10_000.0) * torch.arange(
            half, device=timesteps.device, dtype=torch.float32
        ) / (half - 1)
        angles = timesteps.float()[:, None] * exponent.exp()[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        embedding_dim = dim // 4
        self.net = nn.Sequential(
            SinusoidalTimeEmbedding(embedding_dim),
            nn.Linear(embedding_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timesteps: Tensor) -> Tensor:
        return self.net(timesteps)


class DomainResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = DualBatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = DualBatchNorm2d(out_channels)
        self.time_affine = nn.Linear(time_dim, out_channels * 2)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.skip_norm = DualBatchNorm2d(out_channels) if in_channels != out_channels else None
        self.activation = nn.SiLU()

    def forward(self, x: Tensor, time_embedding: Tensor, branch: Branch) -> Tensor:
        residual = self.skip(x)
        if self.skip_norm is not None:
            residual = self.skip_norm(residual, branch)
        hidden = self.norm1(self.conv1(x), branch)
        scale, shift = self.time_affine(time_embedding).chunk(2, dim=1)
        hidden = hidden * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.activation(hidden)
        hidden = self.norm2(self.conv2(hidden), branch)
        return self.activation(hidden + residual)


class DomainDownBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        spatial_downsample: bool,
    ) -> None:
        super().__init__()
        stride = 2 if spatial_downsample else 1
        self.down = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.normalization = DualBatchNorm2d(out_channels)
        self.block = DomainResBlock(out_channels, out_channels, time_dim)
        self.activation = nn.SiLU()

    def forward(self, x: Tensor, time_embedding: Tensor, branch: Branch) -> Tensor:
        x = self.activation(self.normalization(self.down(x), branch))
        return self.block(x, time_embedding, branch)


class DCCEEncoder(nn.Module):
    """DCCE produces branch-conditioned features at five resolutions."""

    def __init__(
        self,
        image_channels: int = 1,
        filters: Sequence[int] = (32, 64, 128, 256, 512),
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        self.stem = DomainResBlock(image_channels, filters[0], time_dim)
        self.downs = nn.ModuleList(
            DomainDownBlock(
                filters[index - 1],
                filters[index],
                time_dim,
                spatial_downsample=index < len(filters) - 1,
            )
            for index in range(1, len(filters))
        )

    def forward(self, image: Tensor, time_embedding: Tensor, branch: Branch) -> list[Tensor]:
        features = [self.stem(image, time_embedding, branch)]
        for down in self.downs:
            features.append(down(features[-1], time_embedding, branch))
        return features
