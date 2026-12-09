import math
from collections.abc import Iterable
from operator import index

import torch
from torch.nn.functional import mse_loss
from tqdm import tqdm

from ..constraints import ProbeNormalization


class ADSolver:
    def __init__(
        self,
        lr: float = 1e-2,
        object_lr: float | None = None,
        probe_lr: float | None = None,
        name: str = "AD",
        *,
        geometry_lr: float | None = None,
    ) -> None:
        self.lr = lr
        self.object_lr = object_lr
        self.probe_lr = probe_lr
        self.name = name
        self.geometry_lr = geometry_lr

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return mse_loss(prediction, target)

    @torch.enable_grad()
    def solve(
        self,
        model,
        data,
        iterations: int,
        batch_size: int = 16,
        *,
        normalize_probe_at: Iterable[int] = (),
    ) -> list[float]:
        """Fit predicted intensities and return amplitude RMSE per sweep.

        Normalize probe power before fitting at index zero and after each
        specified completed sweep. Sweep indices are local to this call.
        """
        values = data.cbed.detach()
        scan_height, scan_width, _, _ = values.shape
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        device = parameters[0].device

        # Use component-specific rates for the parameters they own.
        rate_overrides: dict[int, float] = {}
        for name, rate in (
            ("object", self.object_lr), ("probe", self.probe_lr), ("geometry", self.geometry_lr)
        ):
            if rate is not None:
                field = getattr(model, name)
                field_parameters = field.parameters() if isinstance(field, torch.nn.Module) else (field,)
                for parameter in field_parameters:
                    rate_overrides[id(parameter)] = rate
        parameters_by_rate: dict[float, list[torch.Tensor]] = {}
        for parameter in parameters:
            rate = rate_overrides.get(id(parameter), self.lr)
            parameters_by_rate.setdefault(rate, []).append(parameter)
        groups = [{"params": group, "lr": rate} for rate, group in parameters_by_rate.items()]

        optimizer = torch.optim.Adam(groups, lr=self.lr)
        num_positions = scan_height * scan_width
        history = []
        constrain_object = getattr(model, "constrain_object_", None)
        constrain_probe = getattr(model, "constrain_probe_", None)
        if constrain_object is not None and not getattr(model.object, "requires_grad", True):
            constrain_object = None
        if constrain_probe is not None and not getattr(model.probe, "requires_grad", True):
            constrain_probe = None
        normalization_sweeps = set(map(index, normalize_probe_at))
        probe_normalization = None
        if iterations > 0 and normalization_sweeps and model.probe.requires_grad:
            probe_normalization = ProbeNormalization.from_cbed(values, is_amplitude=data.is_amplitude)
        if iterations > 0 and constrain_object is not None:
            constrain_object()
        if iterations > 0 and constrain_probe is not None:
            constrain_probe()
        if probe_normalization is not None and 0 in normalization_sweeps:
            probe_normalization.apply_(model.probe)

        with tqdm(range(1, iterations + 1), desc=self.name, unit="iter") as progress:
            for sweep in progress:
                indices = torch.randperm(num_positions, device=values.device)
                squared_error = torch.zeros((), device=device)
                for batch in indices.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model.predict_intensity(batch.to(device))
                    measured = values[batch // scan_width, batch % scan_width].to(prediction).clamp_min(0)
                    if data.is_amplitude:
                        target_intensity = measured.square()
                        target_amplitude = measured
                    else:
                        target_intensity = measured
                        target_amplitude = measured.sqrt()

                    loss = self._loss(prediction, target_intensity)
                    predicted_amplitude = prediction.detach().clamp_min(0).sqrt_()
                    residual = predicted_amplitude - target_amplitude
                    squared_error = squared_error + residual.square().sum()
                    loss.backward()
                    optimizer.step()
                    if constrain_probe is not None:
                        constrain_probe()

                if constrain_object is not None:
                    constrain_object()
                if probe_normalization is not None and sweep in normalization_sweeps:
                    probe_normalization.apply_(model.probe)
                rmse = math.sqrt(squared_error.item() / values.numel())
                history.append(rmse)
                progress.set_postfix_str(f"Amplitude RMSE={rmse:.6g}", refresh=False)
        return history
