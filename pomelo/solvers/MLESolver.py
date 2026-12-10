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

    def _loss_and_squared_error(
        self, prediction: torch.Tensor, measured: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predicted_intensity = prediction.clamp_min(0)
        epsilon = max(1e-8, torch.finfo(prediction.dtype).tiny)
        if self.noise_model == "poisson":
            loss = poisson_nll_loss(predicted_intensity, measured, log_input=False, eps=epsilon)
            target_amplitude = measured.sqrt()
        else:
            target_amplitude = measured.sqrt_()
            predicted_amplitude = (predicted_intensity + epsilon).sqrt()
            loss = mse_loss(predicted_amplitude, target_amplitude)
        return loss, self._amplitude_squared_error(prediction, target_amplitude)
