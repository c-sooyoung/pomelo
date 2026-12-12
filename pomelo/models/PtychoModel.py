from collections.abc import Callable

import torch
from torch import nn


def _trainable_field(field: torch.Tensor | nn.Module) -> nn.Parameter | nn.Module:
    if isinstance(field, (nn.Parameter, nn.Module)):
        return field
    return nn.Parameter(field)


def _component_name(component: object) -> str:
    return getattr(component, "__name__", type(component).__name__)


class PtychoModel(nn.Module):
    """Compose object and probe fields with a geometry, interaction, and detector.

    The detector maps exit waves to detector waves. Its `intensity` method
    converts those detector waves to predicted measurements.

    Assign scheduled constraints to `object.constraints` and `probe.constraints`.
    The solvers apply the entries in list order.
    """

    def __init__(
        self,
        object: torch.Tensor | nn.Module,
        probe: torch.Tensor | nn.Module,
        geometry,
        interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        detector: nn.Module,
    ) -> None:
        super().__init__()
        self.object = _trainable_field(object)  # cast input object to nn.Parameter
        self.probe = _trainable_field(probe)    # cast input probe  to nn.Parameter
        self.geometry = geometry
        self.interaction = interaction
        self.detector = detector

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if name in ("object", "probe") and value is not None and not hasattr(value, "constraints"):
            value.constraints = []

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "PtychoModel":
        # PyTorch can replace the field parameters when moving or casting the model.
        object_constraints, probe_constraints = self.object.constraints, self.probe.constraints
        super()._apply(fn, recurse=recurse)
        self.object.constraints, self.probe.constraints = object_constraints, probe_constraints
        return self

    def __getstate__(self) -> dict:
        # Carry the lists with the model when copying parameters.
        state = super().__getstate__()
        state["_field_constraints"] = self.object.constraints, self.probe.constraints
        return state

    def __setstate__(self, state: dict) -> None:
        object_constraints, probe_constraints = state.pop("_field_constraints", ([], []))
        super().__setstate__(state)
        self.object.constraints, self.probe.constraints = object_constraints, probe_constraints

    def summary(self) -> None:
        """Print the model components and each field's constraints in application order."""
        interaction = _component_name(self.interaction)
        propagator = getattr(self.interaction, "interslice_propagator", None)
        if propagator is not None:
            interaction += f" ({_component_name(propagator)} interslice propagator)"
        lines = [
            type(self).__name__,
            f"  Geometry  {_component_name(self.geometry)}",
            f"  Interaction  {interaction}",
            f"  Detector  {_component_name(self.detector)}",
        ]

        for label, field in (("Object", self.object), ("Probe", self.probe)):
            description = _component_name(field)
            if isinstance(field, torch.Tensor):
                description += f" {tuple(field.shape)} ({field.dtype}, {field.device})"
            lines.append(f"  {label}  {description}")
            if not field.constraints:
                lines.append("    Constraints  none")
                continue

            lines.append("    Constraints")
            for constraint in field.constraints:
                name = _component_name(constraint)
                operation = getattr(constraint, "constraint", None)
                if operation is not None:
                    name += f"({_component_name(operation)})"
                if not (hasattr(constraint, "sweeps") and hasattr(constraint, "after_batch")):
                    lines.append(f"      {name}")
                    continue
                sweeps = constraint.sweeps
                if sweeps is None:
                    schedule = "all"
                elif isinstance(sweeps, range):
                    schedule = str(sweeps)
                else:
                    schedule = str(sorted(sweeps))
                timing = "after each batch" if constraint.after_batch else "at sweep end"
                lines.append(f"      {name} (sweeps={schedule}, {timing})")

        if self.object.constraints or self.probe.constraints:
            lines.append("  Sweep 0 runs before fitting.")
        print("\n".join(lines))

    def view(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.geometry.sample_object(self.object, idx)
        probes = self.geometry.place_probe(self.probe, idx)
        return patches, probes

    def forward(self, idx: int | torch.Tensor) -> torch.Tensor:
        patches, probes = self.view(idx)
        exit_waves = self.interaction(patches, probes)
        return self.detector(exit_waves)

    def predict_intensity(self, idx: int | torch.Tensor) -> torch.Tensor:
        return self.detector.intensity(self(idx))

    def constrain_object_(self, *, sweep: int | None = None, after_batch: bool = False) -> None:
        """Apply the object constraints due at this event. Omit sweep to apply all."""
        for constraint in self.object.constraints:
            constraint.apply_(self.object, sweep, after_batch=after_batch)

    def constrain_probe_(self, *, sweep: int | None = None, after_batch: bool = False) -> None:
        """Apply the probe constraints due at this event. Omit sweep to apply all."""
        for constraint in self.probe.constraints:
            constraint.apply_(self.probe, sweep, after_batch=after_batch)

    @torch.no_grad()
    def update_patch(self, idx: int | torch.Tensor, delta: torch.Tensor, **options) -> None:
        self.geometry.add_to_object_(self.object, idx, delta, **options)
