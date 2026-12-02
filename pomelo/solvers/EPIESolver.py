import math
from operator import index
from typing import Protocol

import torch


class _ProjectionOps(Protocol):
    def view(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def project_detector(
        self, exit_wave: torch.Tensor, amplitude: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def apply_updates(
        self, idx: int | torch.Tensor, object_update: torch.Tensor | None, probe_update: torch.Tensor | None
    ) -> None: ...


class _ProjectionModel(Protocol):
    scan_shape: tuple[int, int]
    detector_shape: tuple[int, int]

    @property
    def probe(self) -> torch.Tensor: ...

    @property
    def projections(self) -> _ProjectionOps | None: ...


class _DiffractionData(Protocol):
    @property
    def cbed(self) -> torch.Tensor: ...

    @property
    def is_amplitude(self) -> bool: ...


def _valid_pixels(
    values: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor | None, int]:
    if mask is None:
        minimum, maximum = torch.aminmax(values)
        if not bool(torch.isfinite(minimum) & torch.isfinite(maximum)):
            raise ValueError("measured diffraction values must be finite on valid pixels")
        return None, values.numel()

    mask = torch.as_tensor(mask, device=values.device)
    if mask.dtype != torch.bool:
        raise TypeError("mask must be boolean")
    try:
        mask = torch.broadcast_to(mask, values.shape)
    except RuntimeError:
        raise ValueError("mask must broadcast to the CBED dataset shape") from None
    count = int(mask.count_nonzero())
    if count == 0:
        raise ValueError("mask must select at least one detector pixel")
    if not bool((torch.isfinite(values) | ~mask).all()):
        raise ValueError("measured diffraction values must be finite on valid pixels")
    return mask, count


class EPIESolver:
    """Extended ptychographical iterative engine for single-slice models.

    Set either step size to zero to hold that parameter fixed. The model's
    projection adapter also honors frozen object and probe parameters.
    ``seed`` controls the order of the shuffled scan positions for each run.
    """

    def __init__(
        self,
        *,
        object_step: float = 0.8,
        probe_step: float = 0.2,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        for name, value in (("object_step", object_step), ("probe_step", probe_step)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.object_step = object_step
        self.probe_step = probe_step
        self.shuffle = shuffle
        self.seed = seed

    @torch.no_grad()
    def run(
        self,
        model: _ProjectionModel,
        data: _DiffractionData,
        *,
        iterations: int,
        batch_size: int = 1,
        mask: torch.Tensor | None = None,
        print_every: int = 1,
    ) -> list[float]:
        """Update the model in place and return the amplitude RMSE of each sweep.

        ``data.cbed`` is indexed by ``(scan_y, scan_x, detector_y, detector_x)``.
        ``data.is_amplitude`` indicates square-root intensity storage.
        Each sweep visits every scan position once. A batch uses the object and
        probe at the start of that batch, sums object updates, and averages
        probe updates. The default ``batch_size=1`` updates after each position.
        Overlap within a batch can increase the effective object step.
        The error uses the prediction immediately before each batch update,
        averaged over valid pixels.
        The optional boolean ``mask`` broadcasts to the dataset shape, with
        ``True`` marking measured pixels. Negative measurements count as zero.
        ``print_every`` sets the reporting interval. Use zero for a quiet run.
        Reporting includes the final iteration.
        """
        iterations = index(iterations)
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        batch_size = index(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        batched = batch_size > 1
        print_every = index(print_every)
        if print_every < 0:
            raise ValueError("print_every must be non-negative")
        projections = getattr(model, "projections", None)
        if projections is None or not all(
            callable(getattr(projections, name, None))
            for name in ("view", "project_detector", "apply_updates")
        ):
            raise ValueError("ePIE requires a model that provides single-slice projection operations")

        values = data.cbed.detach()
        if values.shape != (*model.scan_shape, *model.detector_shape) or values.numel() == 0:
            raise ValueError("the CBED dataset must match the model's scan and detector shapes")
        mask, valid_count = _valid_pixels(values, mask)
        device, dtype = model.probe.device, model.probe.real.dtype
        epsilon = torch.finfo(dtype).eps
        scan_height, scan_width = model.scan_shape
        num_positions = scan_height * scan_width
        generator = None if self.seed is None else torch.Generator(device="cpu").manual_seed(self.seed)
        history = []

        for iteration in range(1, iterations + 1):
            indices = range(num_positions)
            if self.shuffle:
                indices = torch.randperm(num_positions, generator=generator, device="cpu").tolist()
            if batched:
                measurement_indices = torch.as_tensor(indices, dtype=torch.long, device=values.device)
                model_indices = measurement_indices.to(device)
                batches = zip(measurement_indices.split(batch_size), model_indices.split(batch_size))
            else:
                batches = zip(indices, indices)
            error = torch.zeros((), device=device, dtype=dtype)
            for measurement_idx, idx in batches:
                scan_y, scan_x = measurement_idx // scan_width, measurement_idx % scan_width
                amplitude = values[scan_y, scan_x].to(device=device, dtype=dtype).clamp_min(0)
                if not data.is_amplitude:
                    amplitude.sqrt_()
                valid = None if mask is None else mask[scan_y, scan_x].to(device=device)

                patch, probe = projections.view(idx)
                correction, residual = projections.project_detector(probe * patch, amplitude, valid)
                error += residual.square().sum()

                object_update = None
                if self.object_step:
                    probe_peak = probe.abs().square().amax(dim=(-2, -1), keepdim=batched).clamp_min(epsilon)
                    object_update = self.object_step * probe.conj() * correction / probe_peak
                probe_update = None
                if self.probe_step:
                    object_peak = patch.abs().square().amax(dim=(-2, -1), keepdim=batched).clamp_min(epsilon)
                    probe_update = self.probe_step * patch.conj() * correction / object_peak
                projections.apply_updates(idx, object_update, probe_update)

            rmse = math.sqrt(error.item() / valid_count)
            history.append(rmse)
            if print_every and (iteration % print_every == 0 or iteration == iterations):
                print(f"Iteration {iteration}/{iterations}  Amplitude RMSE {rmse:.6g}", flush=True)
        return history
