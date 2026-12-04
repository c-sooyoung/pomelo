from collections.abc import Callable

import torch
from torch import nn


class Multislice(nn.Module):
    """Apply patches in (..., slice, y, x) order with propagation between slices."""

    def __init__(
        self,
        interslice_propagator: Callable[[torch.Tensor], torch.Tensor],
        slice_interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.mul,
    ) -> None:
        super().__init__()
        self.interslice_propagator = interslice_propagator
        self.slice_interaction = slice_interaction

    def forward(self, patches: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        return self._propagate(patches, probes)

    def forward_with_incident(
        self, patches: torch.Tensor, probes: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        incident_waves: list[torch.Tensor] = []
        exit_waves = self._propagate(patches, probes, incident_waves)
        return exit_waves, incident_waves

    def _propagate(
        self,
        patches: torch.Tensor,
        probes: torch.Tensor,
        incident_waves: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        first_slice, *remaining_slices = patches.unbind(dim=-3)
        if incident_waves is not None:
            incident_waves.append(probes)
        waves = self.slice_interaction(first_slice, probes)
        for patch in remaining_slices:
            incident = self.interslice_propagator(waves)
            if incident_waves is not None:
                incident_waves.append(incident)
            waves = self.slice_interaction(patch, incident)
        return waves
