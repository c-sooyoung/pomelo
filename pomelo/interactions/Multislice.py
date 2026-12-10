from collections.abc import Callable, Iterator, Sequence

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

    def backpropagate(
        self, patches: torch.Tensor, exit_correction: torch.Tensor,
    ) -> Iterator[tuple[int, torch.Tensor]]:
        """Yield corrections after each multiplicative slice in reverse order."""
        slices = patches.unbind(dim=-3)
        correction = exit_correction
        for layer in reversed(range(1, len(slices))):
            yield layer, correction
            incident_correction = self.slice_interaction(slices[layer].conj(), correction)
            correction = self.interslice_propagator.adjoint(incident_correction)
        yield 0, correction

    def object_response(
        self,
        patches: torch.Tensor,
        patch_updates: torch.Tensor,
        incident_waves: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Return the first-order exit-wave change from object patch updates."""
        slices = patches.unbind(dim=-3)
        updates = patch_updates.unbind(dim=-3)
        response = self.slice_interaction(updates[0], incident_waves[0])
        for patch, update, incident in zip(slices[1:], updates[1:], incident_waves[1:]):
            response = self.slice_interaction(patch, self.interslice_propagator(response))
            response = response + self.slice_interaction(update, incident)
        return response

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
