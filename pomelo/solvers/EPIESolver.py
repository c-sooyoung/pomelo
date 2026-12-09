import math
from collections.abc import Iterable
from operator import index

import torch
from tqdm import tqdm

from ..constraints import ProbeNormalization
from ..interactions import Multislice


def _valid_pixels(values: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    if mask is None:
        return None, values.numel()
    mask = torch.as_tensor(mask, device=values.device)
    mask = torch.broadcast_to(mask, values.shape)
    count = int(mask.count_nonzero())
    return mask, count


def _detector_correction(
    waves: torch.Tensor, amplitude: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project the joint amplitude of the detector modes onto the measurement."""
    predicted = torch.linalg.vector_norm(waves, dim=-3)
    residual = amplitude - predicted
    if mask is not None:
        residual = residual.masked_fill(~mask, 0)

    zero_amplitude = predicted == 0
    direction = waves / predicted.masked_fill(zero_amplitude, 1).unsqueeze(-3)
    # A zero wave has no mode direction. Assign its correction to the first mode.
    direction.select(-3, 0).masked_fill_(zero_amplitude, 1)
    return direction * residual.unsqueeze(-3), residual


class EPIESolver:
    """Fit multiplicative object slices and probe modes by detector projection."""

    def __init__(
        self,
        object_step: float = 0.8,
        probe_step: float = 0.2,
        shuffle: bool = True,
        seed: int | None = None,
        name: str = "EPIE",
    ) -> None:
        self.object_step = object_step
        self.probe_step = probe_step
        self.shuffle = shuffle
        self.seed = seed
        self.name = name

    @torch.no_grad()
    def solve(
        self,
        model,
        data,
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
            raise ValueError("ePIE expects a 2D object or a slice stack with Multislice interaction")
        if multislice and object.shape[0] > 1:
            if not callable(getattr(interaction.interslice_propagator, "adjoint", None)):
                raise ValueError("Multislice ePIE requires an interslice propagator with adjoint(waves)")
        update_object = self.object_step > 0 and object.requires_grad
        update_probe = self.probe_step > 0 and probe.requires_grad
        values = data.cbed.detach()
        scan_height, scan_width, _, _ = values.shape
        mask, valid_count = _valid_pixels(values, mask)
        device, dtype = probe.device, probe.real.dtype
        num_positions = scan_height * scan_width
        generator = None if self.seed is None else torch.Generator(device="cpu").manual_seed(self.seed)
        history = []
        constrain_object = getattr(model, "constrain_object_", None)
        constrain_probe = getattr(model, "constrain_probe_", None)
        normalization_sweeps = set(map(index, normalize_probe_at))
        probe_normalization = None
        if iterations > 0 and update_probe and normalization_sweeps:
            probe_normalization = ProbeNormalization.from_cbed(values, is_amplitude=data.is_amplitude)
        if iterations > 0 and update_object and constrain_object is not None:
            constrain_object()
        if iterations > 0 and update_probe and constrain_probe is not None:
            constrain_probe()
        if probe_normalization is not None and 0 in normalization_sweeps:
            probe_normalization.apply_(probe)

        with tqdm(range(1, iterations + 1), desc=self.name, unit="iter") as progress:
            for sweep in progress:
                if self.shuffle:
                    indices = torch.randperm(num_positions, generator=generator, device="cpu")
                else:
                    indices = torch.arange(num_positions, device="cpu")
                error = torch.zeros((), device=device, dtype=dtype)
                for batch in indices.to(values.device).split(batch_size):
                    idx = batch.to(device)
                    scan_y, scan_x = batch // scan_width, batch % scan_width
                    amplitude = values[scan_y, scan_x].to(device=device, dtype=dtype).clamp_min(0)
                    if not data.is_amplitude:
                        amplitude.sqrt_()
                    valid = None if mask is None else mask[scan_y, scan_x].to(device)

                    residual = self._update_batch(model, idx, amplitude, valid, update_object, update_probe)
                    error += residual.square().sum()
                    if update_probe and constrain_probe is not None:
                        constrain_probe()

                if update_object and constrain_object is not None:
                    constrain_object()
                if probe_normalization is not None and sweep in normalization_sweeps:
                    probe_normalization.apply_(probe)
                rmse = math.sqrt(error.item() / valid_count)
                history.append(rmse)
                progress.set_postfix_str(f"Amplitude RMSE={rmse:.6g}", refresh=False)
        return history

    def _update_batch(
        self,
        model,
        idx: torch.Tensor,
        amplitude: torch.Tensor,
        mask: torch.Tensor | None,
        update_object: bool,
        update_probe: bool,
    ) -> torch.Tensor:
        patches, placed_probes = model.view(idx)
        interaction = model.interaction
        multislice = isinstance(interaction, Multislice)
        if multislice:
            exit_waves, incident_waves = interaction.forward_with_incident(patches, placed_probes)
            slices = patches.unbind(dim=-3)
        else:
            exit_waves = interaction(patches, placed_probes)
            incident_waves = (placed_probes,)
            slices = (patches,)

        propagator = model.detector_propagator
        detector_waves = propagator(exit_waves)
        detector_modes = detector_waves.reshape(len(idx), -1, *detector_waves.shape[-2:])
        detector_delta, residual = _detector_correction(detector_modes, amplitude, mask)
        if not update_object and not update_probe:
            return residual

        # Keep a mode axis for the slice and probe updates.
        correction = propagator.inverse(detector_delta.reshape_as(detector_waves))
        correction = correction.reshape(len(idx), -1, *placed_probes.shape[-2:])
        epsilon = torch.finfo(placed_probes.real.dtype).eps
        object_deltas = []
        for layer in reversed(range(len(slices))):
            patch = slices[layer]
            incident = incident_waves[layer]
            if update_object:
                modes = incident.reshape_as(correction)
                power = modes.abs().square().sum(dim=-3)
                peak = power.amax(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
                object_deltas.append(self.object_step * (modes.conj() * correction).sum(dim=-3) / peak)
            if layer > 0:
                incident_delta = patch.conj().unsqueeze(-3) * correction
                correction = interaction.interslice_propagator.adjoint(incident_delta.reshape_as(incident))
                correction = correction.reshape(len(idx), -1, *placed_probes.shape[-2:])

        probe_delta = None
        if update_probe:
            first_patch = slices[0]
            peak = first_patch.abs().square().amax(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
            mode_delta = self.probe_step * first_patch.conj().unsqueeze(-3) * correction / peak.unsqueeze(-3)
            aligned = model.geometry.unplace_probe(mode_delta.reshape_as(placed_probes), idx)
            probe_delta = aligned.mean(dim=0)

        if update_object:
            object_delta = torch.stack(object_deltas[::-1], dim=-3) if multislice else object_deltas[0]
            model.update_patch(idx, object_delta.to(model.object))
        if probe_delta is not None:
            model.probe.add_(probe_delta)
        return residual
