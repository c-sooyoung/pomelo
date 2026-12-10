import math
from collections.abc import Iterable
from operator import index

import torch
from torch.nn.functional import mse_loss
from tqdm import tqdm

from ..constraints import ProbeNormalization
from ._constraints import constraint_updates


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

    @staticmethod
    def _amplitude_squared_error(
        prediction: torch.Tensor, target_amplitude: torch.Tensor
    ) -> torch.Tensor:
        predicted_amplitude = prediction.detach().clamp_min(0).sqrt_()
        return (predicted_amplitude - target_amplitude).square().sum()

    def _loss_and_squared_error(
        self, prediction: torch.Tensor, measured: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the loss and summed squared amplitude error for an intensity batch."""
        loss = mse_loss(prediction, measured)
        return loss, self._amplitude_squared_error(prediction, measured.sqrt())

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
        scan_height, scan_width, detector_height, detector_width = values.shape
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("AD and MLE require at least one trainable model parameter")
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
        apply_constraints = constraint_updates(
            model,
            update_object=getattr(getattr(model, "object", None), "requires_grad", True),
            update_probe=getattr(getattr(model, "probe", None), "requires_grad", True),
        )
        normalization_sweeps = set(map(index, normalize_probe_at))
        probe_normalization = None
        if iterations > 0 and normalization_sweeps:
            if not isinstance(model.probe, torch.Tensor):
                raise TypeError("Probe normalization requires a tensor-backed probe")
            if model.probe.requires_grad:
                probe_normalization = ProbeNormalization.from_cbed(values, sweeps=normalization_sweeps)
        if iterations > 0:
            apply_constraints(0)
        if probe_normalization is not None:
            probe_normalization.apply_(model.probe, sweep=0)

        with tqdm(range(1, iterations + 1), desc=self.name, unit="iter") as progress:
            for sweep in progress:
                indices = torch.randperm(num_positions, device=values.device)
                squared_error = torch.zeros((), device=device)
                for batch in indices.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model.predict_intensity(batch.to(device))
                    expected_shape = (len(batch), detector_height, detector_width)
                    if prediction.shape != expected_shape:
                        raise ValueError(
                            f"Predicted intensities have shape {tuple(prediction.shape)}. "
                            f"Expected {expected_shape} to match the measured detector pixels."
                        )
                    scan_y, scan_x = batch // scan_width, batch % scan_width
                    # Tensor indexing yields a private batch that the loss can convert in place.
                    loss, batch_squared_error = self._loss_and_squared_error(
                        prediction, values[scan_y, scan_x].to(prediction).clamp_min_(0)
                    )
                    squared_error += batch_squared_error
                    loss.backward()
                    optimizer.step()
                    apply_constraints(sweep, after_batch=True)

                apply_constraints(sweep)
                if probe_normalization is not None:
                    probe_normalization.apply_(model.probe, sweep=sweep)
                rmse = math.sqrt(squared_error.item() / values.numel())
                history.append(rmse)
                progress.set_postfix_str(f"Amplitude RMSE={rmse:.6g}", refresh=False)
        return history
