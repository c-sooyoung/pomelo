import torch

from ..interactions import Multislice
from ..models.PtychoModel import PtychoModel
from ._projection import ProjectionSolver, batch_modes, project_batch, slice_corrections


class EPIESolver(ProjectionSolver):
    """Fit multiplicative object slices and probe modes by detector projection."""

    algorithm = "ePIE"

    def __init__(
        self,
        object_step: float = 0.8,
        probe_step: float = 0.2,
        shuffle: bool = True,
        seed: int | None = None,
        name: str = "EPIE",
    ) -> None:
        super().__init__(object_step, probe_step, shuffle, seed, name)

    def _update_batch(
        self,
        model: PtychoModel,
        idx: torch.Tensor,
        amplitude: torch.Tensor,
        mask: torch.Tensor | None,
        update_object: bool,
        update_probe: bool,
        amplitude_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        patches, incident_waves, correction, residual = project_batch(
            model, idx, amplitude, mask, amplitude_gain, update_object or update_probe,
        )
        if correction is None:
            return residual

        interaction = model.interaction
        multislice = isinstance(interaction, Multislice)
        placed_probes = incident_waves[0]
        epsilon = torch.finfo(placed_probes.real.dtype).eps
        object_deltas = []
        for layer, correction in slice_corrections(interaction, patches, correction):
            if update_object:
                modes = batch_modes(incident_waves[layer])
                power = modes.abs().square().sum(dim=-3)
                peak = power.amax(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
                gradient = (modes.conj() * batch_modes(correction)).sum(dim=-3)
                object_deltas.append(self.object_step * gradient / peak)

        probe_delta = None
        if update_probe:
            first_patch = patches.select(-3, 0) if multislice else patches
            peak = first_patch.abs().square().amax(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
            mode_delta = self.probe_step * first_patch.conj().unsqueeze(-3) * batch_modes(correction)
            mode_delta = mode_delta / peak.unsqueeze(-3)
            aligned = model.geometry.unplace_probe(mode_delta.reshape_as(placed_probes), idx)
            probe_delta = aligned.mean(dim=0)

        if update_object:
            object_delta = torch.stack(object_deltas[::-1], dim=-3) if multislice else object_deltas[0]
            object_delta = object_delta.to(model.object)
            if len(idx) > 1:
                model.update_patch(idx, object_delta, average_overlaps=True)
            else:
                model.update_patch(idx, object_delta)
        if probe_delta is not None:
            model.probe.add_(probe_delta)
        return residual
