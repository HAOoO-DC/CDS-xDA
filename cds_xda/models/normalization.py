from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn


Branch = Literal["alpha", "beta"]
_UPDATE_DBBN_RUNNING_STATS: ContextVar[bool] = ContextVar(
    "update_dbbn_running_stats",
    default=True,
)


@contextmanager
def freeze_dbbn_running_stats():
    token = _UPDATE_DBBN_RUNNING_STATS.set(False)
    try:
        yield
    finally:
        _UPDATE_DBBN_RUNNING_STATS.reset(token)


class DualBatchNorm2d(nn.Module):
    """DBBN: shared convolution weights with branch-specific normalization."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.BatchNorm2d(channels)
        self.beta = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor, branch: Branch) -> Tensor:
        if branch == "alpha":
            normalization = self.alpha
        elif branch == "beta":
            normalization = self.beta
        else:
            raise ValueError(f"unknown branch: {branch!r}")
        if normalization.training and not _UPDATE_DBBN_RUNNING_STATS.get():
            return F.batch_norm(
                x,
                normalization.running_mean,
                normalization.running_var,
                normalization.weight,
                normalization.bias,
                training=False,
                momentum=normalization.momentum,
                eps=normalization.eps,
            )
        return normalization(x)

    @torch.no_grad()
    def copy_alpha_to_beta(self) -> None:
        self.beta.load_state_dict(self.alpha.state_dict())
