from collections.abc import Callable

import torch
from torch import nn


def _trainable_field(field: torch.Tensor | nn.Module) -> nn.Parameter | nn.Module:
    if isinstance(field, (nn.Parameter, nn.Module)):
        return field
    return nn.Parameter(field)


def _intensity(waves: torch.Tensor) -> torch.Tensor:
    return waves.abs().square()


@torch.no_grad()
def _constrain_field_(
    field: torch.Tensor | nn.Module,
    constraint: Callable[[torch.Tensor], torch.Tensor] | None,
) -> None:
    if constraint is not None:
        if isinstance(field, nn.Module):
            raise TypeError("In-place constraints require a tensor-backed field")
        field.copy_(constraint(field))


class PtychoModel(nn.Module):

    def __init__(
        self,
        object: torch.Tensor | nn.Module,
        probe: torch.Tensor | nn.Module,
        geometry,
        detector_propagator: Callable[[torch.Tensor], torch.Tensor],
        interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.mul,
        readout: Callable[[torch.Tensor], torch.Tensor] = _intensity,
        *,
        object_constraint: Callable[[torch.Tensor], torch.Tensor] | None = None,
        probe_constraint: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.object = _trainable_field(object)  # cast input object to nn.Parameter
        self.probe = _trainable_field(probe)    # cast input probe  to nn.Parameter
        self.geometry = geometry
        self.detector_propagator = detector_propagator
        self.interaction = interaction
        self.readout = readout
        self.object_constraint = object_constraint
        self.probe_constraint = probe_constraint

    def view(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.geometry.sample_object(self.object, idx)
        probes = self.geometry.place_probe(self.probe, idx)
        return patches, probes

    def forward(self, idx: int | torch.Tensor) -> torch.Tensor:
        patches, probes = self.view(idx)
        exit_waves = self.interaction(patches, probes)
        return self.detector_propagator(exit_waves)

    def predict_intensity(self, idx: int | torch.Tensor) -> torch.Tensor:
        return self.readout(self(idx))

    def constrain_object_(self) -> None:
        _constrain_field_(self.object, self.object_constraint)

    def constrain_probe_(self) -> None:
        _constrain_field_(self.probe, self.probe_constraint)

    @torch.no_grad()
    def update_patch(self, idx: int | torch.Tensor, delta: torch.Tensor) -> None:
        self.geometry.add_to_object_(self.object, idx, delta)
