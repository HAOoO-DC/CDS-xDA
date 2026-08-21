import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm.auto import tqdm

from .normalization import Branch


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> Tensor:
    positions = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    cumulative = torch.cos(
        ((positions / timesteps) + s) / (1.0 + s) * math.pi * 0.5
    ).square()
    cumulative = cumulative / cumulative[0]
    return (1.0 - cumulative[1:] / cumulative[:-1]).clamp(0.0, 0.999)


def linear_beta_schedule(timesteps: int) -> Tensor:
    scale = 1000.0 / timesteps
    return torch.linspace(scale * 1e-4, scale * 2e-2, timesteps, dtype=torch.float64)


def _extract(values: Tensor, timesteps: Tensor, shape: torch.Size) -> Tensor:
    dimensions = (1,) * (len(shape) - 1)
    return values.gather(0, timesteps).reshape(timesteps.shape[0], *dimensions)


class GaussianDiffusion(nn.Module):
    """DDPM forward process and fixed-variance epsilon-prediction sampler."""

    def __init__(
        self,
        timesteps: int = 1000,
        schedule: str = "cosine",
        cosine_s: float = 0.008,
    ) -> None:
        super().__init__()
        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps, cosine_s)
        elif schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown beta schedule: {schedule}")
        alphas = 1.0 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        cumulative_previous = F.pad(cumulative[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1.0 - cumulative_previous) / (1.0 - cumulative)

        self.timesteps = timesteps
        self.register_buffer("betas", betas.float())
        self.register_buffer("sqrt_alphas_cumprod", cumulative.sqrt().float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - cumulative).sqrt().float())
        self.register_buffer("sqrt_recip_alphas_cumprod", (1.0 / cumulative).sqrt().float())
        self.register_buffer("sqrt_recipm1_alphas_cumprod", (1.0 / cumulative - 1.0).sqrt().float())
        self.register_buffer(
            "posterior_log_variance",
            posterior_variance.clamp_min(1e-20).log().float(),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            (betas * cumulative_previous.sqrt() / (1.0 - cumulative)).float(),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            ((1.0 - cumulative_previous) * alphas.sqrt() / (1.0 - cumulative)).float(),
        )

    @staticmethod
    def label_to_x0(label: Tensor) -> Tensor:
        return (label > 0).float()[:, None] * 2.0 - 1.0

    def q_sample(self, x0: Tensor, timesteps: Tensor, noise: Tensor | None = None) -> Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        signal = _extract(self.sqrt_alphas_cumprod, timesteps, x0.shape) * x0
        perturbation = _extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x0.shape) * noise
        return signal + perturbation

    def training_loss(
        self,
        model: nn.Module,
        condition_image: Tensor,
        label: Tensor,
        branch: Branch,
    ) -> Tensor:
        x0 = self.label_to_x0(label)
        timesteps = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        noisy_mask = self.q_sample(x0, timesteps, noise)
        predicted_noise = model.forward_diffusion(
            noisy_mask,
            timesteps,
            condition_image,
            branch,
        )
        return F.mse_loss(predicted_noise, noise)

    def predict_x0_from_noise(self, noisy_mask: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        return _extract(self.sqrt_recip_alphas_cumprod, timesteps, noisy_mask.shape) * noisy_mask - _extract(
            self.sqrt_recipm1_alphas_cumprod,
            timesteps,
            noisy_mask.shape,
        ) * noise

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        image: Tensor,
        noisy_mask: Tensor,
        timestep: int,
        branch: Branch,
    ) -> Tensor:
        timesteps = torch.full(
            (noisy_mask.shape[0],),
            timestep,
            device=noisy_mask.device,
            dtype=torch.long,
        )
        predicted_noise = model.forward_diffusion(noisy_mask, timesteps, image, branch)
        x0 = self.predict_x0_from_noise(noisy_mask, timesteps, predicted_noise)
        mean = _extract(self.posterior_mean_coef1, timesteps, noisy_mask.shape) * x0
        mean = mean + _extract(self.posterior_mean_coef2, timesteps, noisy_mask.shape) * noisy_mask
        if timestep == 0:
            return mean
        variance = (0.5 * _extract(self.posterior_log_variance, timesteps, noisy_mask.shape)).exp()
        return mean + variance * torch.randn_like(noisy_mask)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        condition_image: Tensor,
        branch: Branch = "beta",
        show_progress: bool = False,
    ) -> Tensor:
        noisy_mask = torch.randn(
            condition_image.shape[0],
            model.mask_channels,
            condition_image.shape[-2],
            condition_image.shape[-1],
            device=condition_image.device,
        )
        timesteps = reversed(range(self.timesteps))
        if show_progress:
            timesteps = tqdm(
                timesteps,
                total=self.timesteps,
                desc="Reverse diffusion",
                leave=False,
                dynamic_ncols=True,
            )
        for timestep in timesteps:
            noisy_mask = self.p_sample(model, condition_image, noisy_mask, timestep, branch)
        return ((noisy_mask + 1.0) * 0.5).clamp(0.0, 1.0)
