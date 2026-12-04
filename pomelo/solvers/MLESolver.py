from typing import Literal

import torch
from torch.nn.functional import mse_loss, poisson_nll_loss

from .ADSolver import ADSolver


class MLESolver(ADSolver):
    def __init__(
        self,
        noise_model: Literal["gaussian", "poisson"] = "gaussian",
        lr: float = 1e-2,
        object_lr: float | None = None,
        probe_lr: float | None = None,
        name: str = "MLE",
        *,
        geometry_lr: float | None = None,
    ) -> None:
        super().__init__(lr, object_lr, probe_lr, name, geometry_lr=geometry_lr)
        self.noise_model = noise_model

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = prediction.clamp_min(0)
        epsilon = max(1e-8, torch.finfo(prediction.dtype).tiny)
        if self.noise_model == "poisson":
            return poisson_nll_loss(prediction, target, log_input=False, eps=epsilon)
        return mse_loss((prediction + epsilon).sqrt(), (target + epsilon).sqrt())
