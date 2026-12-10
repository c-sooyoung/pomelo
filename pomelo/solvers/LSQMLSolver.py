import math
from collections.abc import Callable, Sequence
from operator import index

import torch

from ..geometries import RefinedPatchGeometry
from ..interactions import Multislice
from ..models.PtychoModel import PtychoModel
from ._projection import ProjectionSolver, amplitude_batch, batch_modes, project_batch, slice_corrections


def _real_inner(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return (first.conj() * second).real.flatten(1).sum(dim=1)


def _coupled_steps(
    first_power: torch.Tensor,
    second_power: torch.Tensor,
    coupling: torch.Tensor,
    first_target: torch.Tensor,
    second_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Normalize the Gram matrix so the ridge is relative to the response power.
    scale = (first_power + second_power).clamp_min(torch.finfo(first_power.dtype).tiny)
    first_diag = first_power / scale + 1e-3
    second_diag = second_power / scale + 1e-3
    coupling = coupling / scale
    first_target, second_target = first_target / scale, second_target / scale
    determinant = first_diag * second_diag - coupling.square()
    return (
        (second_diag * first_target - coupling * second_target) / determinant,
        (first_diag * second_target - coupling * first_target) / determinant,
    )


def _least_squares_steps(
    correction: torch.Tensor, responses: list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Fit real step lengths to the complex exit-wave correction at each position."""
    power = [_real_inner(response, response) for response in responses]
    targets = [_real_inner(response, correction) for response in responses]
    if len(responses) == 1:
        tiny = torch.finfo(correction.real.dtype).tiny
        return (targets[0] / (1.001 * power[0]).clamp_min(tiny),)

    coupling = _real_inner(responses[0], responses[1])
    return _coupled_steps(power[0], power[1], coupling, targets[0], targets[1])


def _object_response(
    interaction: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    patches: torch.Tensor,
    patch_updates: torch.Tensor,
    incident: Sequence[torch.Tensor],
) -> torch.Tensor:
    if isinstance(interaction, Multislice):
        return interaction.object_response(patches, patch_updates, incident)
    return interaction(patch_updates, incident[0])


def _sum_on_object(model: PtychoModel, idx: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    canvas = patches.new_zeros(model.object.shape)
    model.geometry.add_to_object_(canvas, idx, patches)
    return canvas


def _precondition(
    gradient: torch.Tensor, illumination: torch.Tensor, damping: float,
) -> torch.Tensor:
    floor = damping * illumination.amax(dim=(-2, -1), keepdim=True)
    return gradient / (illumination + floor).clamp_min(torch.finfo(illumination.dtype).tiny)


class LSQMLSolver(ProjectionSolver):
    """Batched amplitude-likelihood LSQ-ML for a shared object and probe.

    The detector projection and the coupled step lengths follow Odstrčil
    et al. (2018), doi:10.1364/OE.26.003108. This implementation estimates
    illumination weights from each batch.
    It uses multiplicative slices and a unitary detector propagator with
    an inverse. Multislice propagation also requires an interslice adjoint.

    `object_step` and `probe_step` scale the fitted steps. Set either to
    zero to freeze that field. `damping` sets the illumination regularizer
    relative to the peak illumination of each field.

    Set `refine_drift_every` to a positive sweep interval to fit the shared
    linear drift in `RefinedPatchGeometry` with trainable `drift_speed`
    and positive `max_drift_px`. Each pass holds the fields fixed and limits
    the end-of-scan correction to `max_drift_step_px` pixels.
    `refine_affine_every` fits the four shared affine coefficients in the
    same way, with `max_affine_step_px` bounding each pass.
    """

    algorithm = "LSQ-ML"

    def __init__(
        self,
        object_step: float = 0.9,
        probe_step: float = 0.9,
        shuffle: bool = True,
        seed: int | None = None,
        name: str = "LSQML",
        *,
        damping: float = 0.1,
        refine_drift_every: int = 0,
        max_drift_step_px: float = 0.5,
        refine_affine_every: int = 0,
        max_affine_step_px: float = 0.5,
    ) -> None:
        super().__init__(object_step, probe_step, shuffle, seed, name)
        self.damping = damping
        self.refine_drift_every = index(refine_drift_every)
        self.max_drift_step_px = max_drift_step_px
        self.refine_affine_every = index(refine_affine_every)
        self.max_affine_step_px = max_affine_step_px
        for name, interval, limit in (
            ("drift", self.refine_drift_every, max_drift_step_px),
            ("affine", self.refine_affine_every, max_affine_step_px),
        ):
            if interval < 0:
                raise ValueError(f"refine_{name}_every must be zero or a positive sweep interval")
            if interval and (not math.isfinite(limit) or limit <= 0):
                raise ValueError(f"max_{name}_step_px must be finite and positive")

    def _make_sweep_update(
        self,
        model: PtychoModel,
        values: torch.Tensor,
        mask: torch.Tensor | None,
        amplitude_gain: torch.Tensor | None,
        batch_size: int,
    ) -> Callable[[int], None] | None:
        if self.refine_drift_every == 0 and self.refine_affine_every == 0:
            return None
        geometry = model.geometry
        if not isinstance(geometry, RefinedPatchGeometry):
            raise TypeError("LSQ-ML position refinement requires RefinedPatchGeometry")

        num_positions = values.shape[0] * values.shape[1]
        indices = torch.arange(num_positions, device=geometry.patch_origins.device)
        updates = []
        if self.refine_drift_every and geometry.drift_speed.requires_grad and geometry.max_drift_px > 0:
            updates.append((
                self.refine_drift_every, self.max_drift_step_px,
                geometry.scan_fractions(indices)[:, None], geometry.add_drift_,
            ))
        affine = geometry.affine_delta_px
        if self.refine_affine_every and affine is not None and affine.requires_grad:
            updates.append((
                self.refine_affine_every, self.max_affine_step_px,
                geometry.affine_coordinates(indices), geometry.add_affine_,
            ))
        if not updates:
            return None

        def refine_positions(sweep: int) -> None:
            for interval, limit, basis, apply_step in updates:
                if sweep % interval == 0:
                    step = self._fit_position_step(model, values, mask, amplitude_gain, batch_size, basis)
                    step = step * (limit / step.norm().clamp_min(limit))
                    apply_step(step.squeeze(-1))

        return refine_positions

    def _fit_position_step(
        self,
        model: PtychoModel,
        values: torch.Tensor,
        mask: torch.Tensor | None,
        amplitude_gain: torch.Tensor | None,
        batch_size: int,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        geometry = model.geometry
        indices = torch.arange(len(basis), device=values.device)
        # Each coordinate direction has one coefficient per basis function.
        count = 2 * basis.shape[1]
        gram = basis.new_zeros((count, count), dtype=torch.float64)
        target = gram.new_zeros(count)
        for batch in indices.split(batch_size):
            idx = batch.to(model.probe.device)
            amplitude, valid = amplitude_batch(values, batch, mask, model.probe)
            patches, derivative_y, derivative_x = geometry.sample_object_with_position_derivatives(model.object, idx)
            _, incident, correction, _ = project_batch(
                model, idx, amplitude, valid, amplitude_gain, update=True, patches=patches,
            )
            response_y = _object_response(model.interaction, patches, derivative_y, incident)
            response_x = _object_response(model.interaction, patches, derivative_x, incident)
            coupling = _real_inner(response_y, response_x)
            local_gram = torch.stack((
                _real_inner(response_y, response_y), coupling,
                coupling, _real_inner(response_x, response_x),
            ), dim=-1).reshape(-1, 2, 2).to(gram)
            local_target = torch.stack((
                _real_inner(response_y, correction), _real_inner(response_x, correction),
            ), dim=-1).to(gram)
            weights = basis[idx].to(gram)
            gram += torch.einsum("nij,nk,nl->ikjl", local_gram, weights, weights).reshape_as(gram)
            target += torch.einsum("ni,nk->ik", local_target, weights).reshape_as(target)

        power = gram.trace().clamp_min(torch.finfo(gram.dtype).tiny)
        ridge = 1e-3 * torch.eye(count, dtype=gram.dtype, device=gram.device)
        return torch.linalg.solve(gram / power + ridge, target / power).reshape(2, -1)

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
        patches, incident, exit_correction, residual = project_batch(
            model, idx, amplitude, mask, amplitude_gain, update_object or update_probe,
        )
        if exit_correction is None:
            return residual

        interaction = model.interaction
        multislice = isinstance(interaction, Multislice)
        gradients, powers = [], []
        for layer, correction in slice_corrections(interaction, patches, exit_correction):
            if update_object:
                modes = batch_modes(incident[layer])
                gradients.append((modes.conj() * batch_modes(correction)).sum(dim=-3))
                powers.append(modes.abs().square().sum(dim=-3))

        responses = []
        if update_object:
            patch_gradient = torch.stack(gradients[::-1], dim=-3) if multislice else gradients[0]
            patch_power = torch.stack(powers[::-1], dim=-3) if multislice else powers[0]
            object_illumination = _sum_on_object(model, idx, patch_power)
            object_gradient = _sum_on_object(model, idx, patch_gradient)
            object_direction = _precondition(object_gradient, object_illumination, self.damping).to(model.object)
            patch_updates = model.geometry.sample_object(object_direction, idx)
            responses.append(_object_response(interaction, patches, patch_updates, incident))

        if update_probe:
            first_patch = patches.select(-3, 0) if multislice else patches
            probe_delta = first_patch.conj().unsqueeze(-3) * batch_modes(correction)
            probe_gradient = model.geometry.unplace_probe(probe_delta.reshape_as(incident[0]), idx).sum(dim=0)
            # Use the entrance slice as the diagonal weight for the probe.
            patch_transmission = first_patch.abs().square().to(incident[0])
            probe_power = model.geometry.unplace_probe(patch_transmission, idx).real.clamp_min(0)
            probe_illumination = probe_power.sum(dim=0)
            probe_direction = _precondition(probe_gradient, probe_illumination, self.damping).to(model.probe)
            placed_direction = model.geometry.place_probe(probe_direction, idx)
            responses.append(interaction(patches, placed_direction))

        steps = iter(_least_squares_steps(exit_correction, responses))
        tiny = torch.finfo(exit_correction.real.dtype).tiny
        if update_object:
            # Merge the per-position steps with the same illumination weights as the directions.
            shape = (-1,) + (1,) * (patch_power.ndim - 1)
            weighted_steps = _sum_on_object(model, idx, patch_power * next(steps).reshape(shape))
            object_scale = weighted_steps / object_illumination.clamp_min(tiny)
            model.object.add_(object_direction * object_scale, alpha=self.object_step)
        if update_probe:
            weighted_steps = (probe_power * next(steps)[:, None, None]).sum(dim=0)
            probe_scale = weighted_steps / probe_illumination.clamp_min(tiny)
            model.probe.add_(probe_direction * probe_scale, alpha=self.probe_step)
        return residual
