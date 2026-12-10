import math
from collections.abc import Sequence

import torch
from torch import nn

from .PatchGeometry import PatchGeometry, _field_tensor, _scale_patch


class RefinedPatchGeometry(PatchGeometry):
    """Refine positions with bilinear object sampling on the probe grid.

    A positive `max_affine_px` enables a shared affine transform about the
    nominal scan center. It bounds the affine displacement in object pixels.
    Set the subpixel and drift limits to zero for an affine-only grid.
    """

    def __init__(
        self,
        positions_px: torch.Tensor,
        patch_shape: Sequence[int],
        max_subpixel_px: float = 0.5,
        max_drift_px: float = 16.0,
        *,
        max_affine_px: float = 0.0,
    ) -> None:
        if max_affine_px < 0:
            raise ValueError("max_affine_px must be nonnegative")
        # Reserve an extra bilinear neighbor at the edge of the affine range.
        padding = math.ceil(max_subpixel_px + max_drift_px + max_affine_px) + int(max_affine_px > 0)
        super().__init__(positions_px + padding, patch_shape)
        self.object_shape = tuple(size + padding for size in self.object_shape)
        self.max_subpixel_px = max_subpixel_px
        self.max_drift_px = max_drift_px
        self.max_affine_px = max_affine_px
        shifts = self.fractional_shifts
        self.subpixel_offsets = nn.Parameter(torch.zeros_like(shifts), requires_grad=max_subpixel_px > 0)
        self.drift_speed = nn.Parameter(shifts.new_zeros(2), requires_grad=max_drift_px > 0)
        scan_index = torch.arange(len(shifts), dtype=shifts.dtype, device=shifts.device)
        self.register_buffer("_scan_index_fraction", scan_index / max(len(shifts) - 1, 1), persistent=False)
        if max_affine_px > 0:
            centered = positions_px.detach().to(shifts)
            centered = centered - centered.mean(dim=0)
            radius = torch.linalg.vector_norm(centered, dim=-1).amax().clamp_min(1)
            self.register_buffer("_affine_radius_px", radius)
            self.register_buffer("_affine_coordinates", centered / radius)
            self.affine_delta_px = nn.Parameter(shifts.new_zeros((2, 2)))
        else:
            self.register_parameter("affine_delta_px", None)

    def _position_components(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._scan_index(idx)
        origins, fractional = self.patch_origins[idx], self.fractional_shifts[idx].real
        subpixel = self.subpixel_offsets[idx].real.clamp(-self.max_subpixel_px, self.max_subpixel_px)
        drift_speed = self.drift_speed.real.clamp(-self.max_drift_px, self.max_drift_px)
        drift = drift_speed * self.scan_fractions(idx)[..., None]
        adjusted = fractional + subpixel + drift
        if self.affine_delta_px is not None:
            affine = self._bound_affine(self.affine_delta_px.real)
            adjusted = adjusted + self.affine_coordinates(idx) @ affine.T
        whole_pixels = adjusted.floor().long()
        return origins + whole_pixels, adjusted - whole_pixels

    def affine_coordinates(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Return centered (y, x) coordinates normalized by the scan radius."""
        return self._affine_coordinates[self._scan_index(idx)].real

    def affine_matrix(self) -> torch.Tensor:
        """Return the fitted matrix in (y, x) pixel coordinates."""
        shifts = self.fractional_shifts.real
        identity = torch.eye(2, dtype=shifts.dtype, device=shifts.device)
        if self.affine_delta_px is None:
            return identity
        return identity + self._bound_affine(self.affine_delta_px.real) / self._affine_radius_px.real

    def _bound_affine(self, delta: torch.Tensor) -> torch.Tensor:
        # Each normalized position has norm at most one.
        return delta * (self.max_affine_px / delta.norm().clamp_min(self.max_affine_px))

    @torch.no_grad()
    def add_affine_(self, delta_px: torch.Tensor) -> None:
        """Apply an increment in pixels per normalized scan coordinate."""
        if self.affine_delta_px is None:
            raise ValueError("Set max_affine_px to enable affine refinement")
        current = self.affine_delta_px.real
        updated = self._bound_affine(current) + delta_px.to(current)
        self.affine_delta_px.copy_(self._bound_affine(updated))

    def scan_fractions(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Return the acquisition-order fractions used by the linear drift."""
        return self._scan_index_fraction[self._scan_index(idx)].real

    @torch.no_grad()
    def add_drift_(self, delta_px: torch.Tensor) -> None:
        """Add a (y, x) end-of-scan correction in pixels within the reserved padding."""
        drift = self.drift_speed.real.clamp(-self.max_drift_px, self.max_drift_px)
        updated = (drift + delta_px.to(drift)).clamp(-self.max_drift_px, self.max_drift_px)
        self.drift_speed.copy_(updated)

    def _bilinear_neighbors(
        self, idx: int | torch.Tensor, object_shape: Sequence[int]
    ) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], torch.Tensor, torch.Tensor]:
        origins, shifts = self._position_components(idx)
        rows = origins[..., 0, None, None] + self._rows
        columns = origins[..., 1, None, None] + self._columns
        next_rows = (rows + 1).clamp_max(object_shape[0] - 1)
        next_columns = (columns + 1).clamp_max(object_shape[1] - 1)
        dy = shifts[..., 0, None, None]
        dx = shifts[..., 1, None, None]
        neighbors = ((rows, columns), (next_rows, columns), (rows, next_columns), (next_rows, next_columns))
        return neighbors, dy, dx

    def _object_samples(
        self, idx: int | torch.Tensor, object_shape: Sequence[int]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], ...]:
        neighbors, dy, dx = self._bilinear_neighbors(idx, object_shape)
        weights = self._bilinear_weights(dy, dx)
        return tuple((row, column, weight) for (row, column), weight in zip(neighbors, weights))

    @staticmethod
    def _bilinear_weights(dy: torch.Tensor, dx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (1 - dy) * (1 - dx), dy * (1 - dx), (1 - dy) * dx, dy * dx

    def sample_object_with_position_derivatives(
        self, object: torch.Tensor | nn.Module, idx: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return patches and their derivatives per pixel of motion along y and x."""
        field = _field_tensor(object)
        neighbors, dy, dx = self._bilinear_neighbors(idx, field.shape[-2:])
        spatial_first = field.movedim((-2, -1), (0, 1))
        corners = tuple(spatial_first[row, column] for row, column in neighbors)
        top_left, bottom_left, top_right, bottom_right = corners
        weights = self._bilinear_weights(dy, dx)
        patch = _scale_patch(top_left, weights[0])
        for corner, weight in zip(corners[1:], weights[1:]):
            patch = patch + _scale_patch(corner, weight)
        derivative_y = _scale_patch(bottom_left - top_left, 1 - dx) + _scale_patch(bottom_right - top_right, dx)
        derivative_x = _scale_patch(top_right - top_left, 1 - dy) + _scale_patch(bottom_right - bottom_left, dy)
        spatial_axes = (dy.ndim - 2, dy.ndim - 1)
        return (
            patch.movedim(spatial_axes, (-2, -1)),
            derivative_y.movedim(spatial_axes, (-2, -1)),
            derivative_x.movedim(spatial_axes, (-2, -1)),
        )

    def place_probe(self, probe: torch.Tensor | nn.Module, idx: int | torch.Tensor) -> torch.Tensor:
        wave = _field_tensor(probe)
        return wave.expand(*idx.shape, *wave.shape) if isinstance(idx, torch.Tensor) else wave

    def unplace_probe(self, waves: torch.Tensor, idx: int | torch.Tensor) -> torch.Tensor:
        return waves
