import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from operator import index

import torch
from tqdm import tqdm

from ..CBEDDataset import CBEDDataset
from ..constraints import ProbeNormalization
from ..interactions import Multislice
from ..models.PtychoModel import PtychoModel
from ._constraints import constraint_updates


def _valid_pixels(
    values: torch.Tensor, mask: torch.Tensor | None, algorithm: str,
) -> tuple[torch.Tensor | None, int]:
    if mask is None:
        return None, values.numel()
    mask = torch.as_tensor(mask, dtype=torch.bool, device=values.device)
    mask = torch.broadcast_to(mask, values.shape)
    count = int(mask.count_nonzero())
    if count == 0:
        raise ValueError(f"{algorithm} requires at least one valid detector pixel")
    return mask, count


def _detector_gain(
    gain: float | torch.Tensor | None,
    probe: torch.Tensor,
    detector_shape: tuple[int, int],
    mask: torch.Tensor | None,
    algorithm: str,
) -> torch.Tensor | None:
    if gain is None:
        return None

    gain = torch.as_tensor(gain, device=probe.device, dtype=probe.real.dtype)
    gain = torch.broadcast_to(gain, detector_shape)
    if mask is not None:
        valid_pixels = mask.any(dim=(0, 1)).to(gain.device)
        gain = gain.masked_fill(~valid_pixels, 1)
    if not (gain.isfinite() & (gain > 0)).all():
        raise ValueError(f"{algorithm} detector gain must be finite and positive on valid pixels")
    return gain


def _detector_correction(
    waves: torch.Tensor,
    amplitude: torch.Tensor,
    mask: torch.Tensor | None,
    amplitude_gain: torch.Tensor | None = None,
    *,
    blur: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the detector-wave correction from the joint amplitude residual."""
    predicted = torch.linalg.vector_norm(waves, dim=-3)
    if blur is not None:
        predicted = blur(predicted.square()).sqrt()
    if predicted.shape != amplitude.shape:
        raise ValueError(
            f"Predicted detector amplitude has shape {tuple(predicted.shape)}. "
            f"Expected {tuple(amplitude.shape)}. Check the detector mode axis."
        )
    detected_amplitude = predicted if amplitude_gain is None else predicted * amplitude_gain
    residual = amplitude - detected_amplitude
    if mask is not None:
        residual = residual.masked_fill(~mask, 0)
    correction = residual if amplitude_gain is None else residual / amplitude_gain

    if blur is not None:
        # The symmetric Gaussian is its own adjoint. Backpropagate through the
        # square root and blur before converting the intensity update to waves.
        ratio = correction / predicted.clamp_min(torch.finfo(predicted.dtype).eps)
        return waves * blur(ratio).unsqueeze(-3), residual

    zero_amplitude = predicted == 0
    direction = waves / predicted.masked_fill(zero_amplitude, 1).unsqueeze(-3)
    # A zero wave has no mode direction. Assign its correction to the first mode.
    direction.select(-3, 0).masked_fill_(zero_amplitude, 1)
    return direction * correction.unsqueeze(-3), residual


def project_batch(
    model: PtychoModel,
    idx: torch.Tensor,
    amplitude: torch.Tensor,
    mask: torch.Tensor | None,
    amplitude_gain: torch.Tensor | None,
    update: bool,
    *,
    patches: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor | None, torch.Tensor]:
    """Return patches, incident waves, the exit-wave correction, and detector residual."""
    if patches is None:
        patches, probes = model.view(idx)
    else:
        probes = model.geometry.place_probe(model.probe, idx)
    interaction = model.interaction
    if isinstance(interaction, Multislice):
        exit_waves, incident = interaction.forward_with_incident(patches, probes)
    else:
        exit_waves = interaction(patches, probes)
        incident = (probes,)

    detector = model.detector
    detector_waves = detector(exit_waves)
    mode_axis = detector.mode_axis
    detector_modes = detector_waves.unsqueeze(-3) if mode_axis is None else detector_waves.movedim(mode_axis, -3)
    blur = detector.blur_intensity if getattr(detector, "blur_kernel", None) is not None else None
    detector_delta, residual = _detector_correction(detector_modes, amplitude, mask, amplitude_gain, blur=blur)

    correction = None
    if update:
        detector_delta = detector_delta.squeeze(-3) if mode_axis is None else detector_delta.movedim(-3, mode_axis)
        correction = detector.inverse(detector_delta)
    return patches, incident, correction, residual


def slice_corrections(
    interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    patches: torch.Tensor,
    correction: torch.Tensor,
) -> Iterable[tuple[int, torch.Tensor]]:
    if isinstance(interaction, Multislice):
        return interaction.backpropagate(patches, correction)
    return ((0, correction),)


def batch_modes(waves: torch.Tensor) -> torch.Tensor:
    """Keep an explicit mode axis for the object and probe updates."""
    return waves.reshape(len(waves), -1, *waves.shape[-2:])


def amplitude_batch(
    values: torch.Tensor,
    batch: torch.Tensor,
    mask: torch.Tensor | None,
    probe: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    scan_width = values.shape[1]
    scan_y, scan_x = batch // scan_width, batch % scan_width
    amplitude = values[scan_y, scan_x].to(device=probe.device, dtype=probe.real.dtype)
    amplitude.clamp_min_(0).sqrt_()
    valid = None if mask is None else mask[scan_y, scan_x].to(probe.device)
    return amplitude, valid


class ProjectionSolver(ABC):
    """Shared scan loop for square-law detectors with unitary wave propagation."""

    algorithm: str

    def __init__(
        self,
        object_step: float,
        probe_step: float,
        shuffle: bool,
        seed: int | None,
        name: str,
    ) -> None:
        self.object_step = object_step
        self.probe_step = probe_step
        self.shuffle = shuffle
        self.seed = seed
        self.name = name

    @torch.no_grad()
    def solve(
        self,
        model: PtychoModel,
        data: CBEDDataset,
        iterations: int,
        batch_size: int = 1,
        mask: torch.Tensor | None = None,
        *,
        normalize_probe_at: Iterable[int] = (),
    ) -> list[float]:
        """Update the model in place and return amplitude RMSE per sweep.

        Normalize probe power before fitting at index zero and after each
        specified completed sweep. Sweep indices are local to this call.
        """
        iterations, batch_size = index(iterations), index(batch_size)
        object, probe = model.object, model.probe
        interaction = model.interaction
        multislice = isinstance(interaction, Multislice)
        if object.ndim != (3 if multislice else 2):
            raise ValueError(f"{self.algorithm} expects a 2D object or a slice stack with Multislice interaction")
        if multislice and object.shape[0] > 1:
            if not callable(getattr(interaction.interslice_propagator, "adjoint", None)):
                raise ValueError(f"Multislice {self.algorithm} requires an interslice propagator with adjoint(waves)")
        update_object = self.object_step > 0 and object.requires_grad
        update_probe = self.probe_step > 0 and probe.requires_grad
        detector = model.detector
        if not getattr(detector, "is_unitary", True) or not callable(getattr(detector, "inverse", None)):
            raise ValueError(f"{self.algorithm} requires unitary detector propagation with an inverse")
        values = data.cbed.detach()
        scan_height, scan_width, detector_height, detector_width = values.shape
        mask, valid_count = _valid_pixels(values, mask, self.algorithm)
        gain = _detector_gain(detector.gain, probe, (detector_height, detector_width), mask, self.algorithm)
        amplitude_gain = None if gain is None else gain.sqrt()
        sweep_update = self._make_sweep_update(model, values, mask, amplitude_gain, batch_size)
        device, dtype = probe.device, probe.real.dtype
        num_positions = scan_height * scan_width
        generator = None if self.seed is None else torch.Generator(device="cpu").manual_seed(self.seed)
        history = []
        apply_constraints = constraint_updates(model, update_object=update_object, update_probe=update_probe)
        normalization_sweeps = set(map(index, normalize_probe_at))
        probe_normalization = None
        if iterations > 0 and update_probe and normalization_sweeps:
            probe_normalization = ProbeNormalization.from_cbed(
                values, sweeps=normalization_sweeps, mask=mask, gain=gain,
            )
        if iterations > 0:
            apply_constraints(0)
        if probe_normalization is not None:
            probe_normalization.apply_(probe, sweep=0)

        with tqdm(range(1, iterations + 1), desc=self.name, unit="iter") as progress:
            for sweep in progress:
                if self.shuffle:
                    indices = torch.randperm(num_positions, generator=generator, device="cpu")
                else:
                    indices = torch.arange(num_positions, device="cpu")
                error = torch.zeros((), device=device, dtype=dtype)
                for batch in indices.to(values.device).split(batch_size):
                    idx = batch.to(device)
                    amplitude, valid = amplitude_batch(values, batch, mask, probe)

                    residual = self._update_batch(
                        model, idx, amplitude, valid, update_object, update_probe, amplitude_gain
                    )
                    error += residual.square().sum()
                    apply_constraints(sweep, after_batch=True)

                apply_constraints(sweep)
                if probe_normalization is not None:
                    probe_normalization.apply_(probe, sweep=sweep)
                if sweep_update is not None:
                    sweep_update(sweep)
                rmse = math.sqrt(error.item() / valid_count)
                history.append(rmse)
                progress.set_postfix_str(f"Amplitude RMSE={rmse:.6g}", refresh=False)
        return history

    def _make_sweep_update(
        self,
        model: PtychoModel,
        values: torch.Tensor,
        mask: torch.Tensor | None,
        amplitude_gain: torch.Tensor | None,
        batch_size: int,
    ) -> Callable[[int], None] | None:
        """Prepare an optional update after each completed sweep."""
        return None

    @abstractmethod
    def _update_batch(
        self,
        model: PtychoModel,
        idx: torch.Tensor,
        amplitude: torch.Tensor,
        mask: torch.Tensor | None,
        update_object: bool,
        update_probe: bool,
        amplitude_gain: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply the solver update and return the residual measured before it."""
