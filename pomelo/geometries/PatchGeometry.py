import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.functional import grid_sample

from ..utilities.fourier import centered_fft2, centered_ifft2


def _field_tensor(field: torch.Tensor | nn.Module) -> torch.Tensor:
    return field() if isinstance(field, nn.Module) else field


def _scale_patch(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return values
    field_axes = (1,) * (values.ndim - weights.ndim)
    return values * weights.to(values.real).reshape(*weights.shape, *field_axes)


class PatchGeometry(nn.Module):
    patch_origins: torch.Tensor
    fractional_shifts: torch.Tensor
    _rows: torch.Tensor
    _columns: torch.Tensor
    _frequency_y: torch.Tensor
    _frequency_x: torch.Tensor

    def __init__(self, positions_px: torch.Tensor, patch_shape: Sequence[int]) -> None:
        super().__init__()
        positions_px = positions_px.detach()
        height, width = patch_shape
        self.patch_shape = patch_shape

        origins = positions_px.floor().long()
        dtype = positions_px.dtype if positions_px.is_floating_point() else torch.get_default_dtype()
        self.register_buffer("patch_origins", origins)
        self.register_buffer("fractional_shifts", (positions_px - origins).to(dtype))
        last_y, last_x = origins.amax(dim=0).tolist()
        self.object_shape = (last_y + height, last_x + width)

        rows = torch.arange(height, device=positions_px.device)[:, None]
        columns = torch.arange(width, device=positions_px.device)
        self.register_buffer("_rows", rows, persistent=False)
        self.register_buffer("_columns", columns, persistent=False)
        self.register_buffer("_frequency_y", (rows - height // 2).to(dtype) / height, persistent=False)
        self.register_buffer("_frequency_x", (columns - width // 2).to(dtype) / width, persistent=False)

    def _scan_index(self, idx: int | torch.Tensor) -> int | torch.Tensor:
        return idx.to(self.patch_origins.device) if isinstance(idx, torch.Tensor) else idx

    def _position_components(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._scan_index(idx)
        return self.patch_origins[idx], self.fractional_shifts[idx]

    def positions_px(self, idx: int | torch.Tensor | None = None) -> torch.Tensor:
        """Return continuous (y, x) patch origins in object pixels."""
        if idx is None:
            idx = torch.arange(len(self.patch_origins), device=self.patch_origins.device)
        origins, shifts = self._position_components(idx)
        return origins + shifts.real

    def roi(
        self,
        object_field: torch.Tensor | nn.Module,
        scan_shape: tuple[int, int],
        pixel_size_angstrom: tuple[float, float],
        padding_angstrom: float = 0.0,
    ) -> tuple[torch.Tensor, float]:
        """Sample a square ROI from a raster that spans two dimensions."""
        field = _field_tensor(object_field)
        sample_dtype = torch.float64 if field.real.dtype == torch.float64 else torch.float32
        origins = self.positions_px().to(device=field.device, dtype=sample_dtype).reshape(*scan_shape, 2)
        patch_center = origins.new_tensor([size // 2 for size in self.patch_shape])
        pixel_size = origins.new_tensor(pixel_size_angstrom)
        centers_angstrom = (origins + patch_center) * pixel_size

        # Average the scan edges so individual position corrections have less influence.
        span_y = (centers_angstrom[-1] - centers_angstrom[0]).mean(dim=0)
        span_x = (centers_angstrom[:, -1] - centers_angstrom[:, 0]).mean(dim=0)
        perpendicular = torch.stack((span_x[1], -span_x[0]))
        signed_area = span_y @ perpendicular
        if signed_area == 0:
            raise ValueError("A square ROI requires a scan grid that spans two dimensions")

        scan_width = torch.linalg.vector_norm(span_x)
        axis_x = span_x / scan_width
        axis_y = perpendicular * signed_area.sign() / scan_width
        scan_height = signed_area.abs() / scan_width
        shear = (span_y @ axis_x).abs()
        # Fit a centered square inside the averaged scan bounds, allowing for shear.
        side_angstrom = torch.minimum(scan_height, scan_width / (1 + shear / scan_height)).item()
        side_angstrom += 2 * padding_angstrom

        samples = max(1, round(side_angstrom / min(pixel_size_angstrom)))
        offsets = (torch.arange(samples, device=field.device, dtype=sample_dtype) + 0.5) / samples
        offsets = (offsets - 0.5) * side_angstrom
        center = centers_angstrom.mean(dim=(0, 1))
        grid_px = (center + offsets[:, None, None] * axis_y + offsets[None, :, None] * axis_x) / pixel_size

        height, width = field.shape[-2:]
        grid = ((grid_px + 0.5) * 2 / grid_px.new_tensor((height, width)) - 1).flip(-1)
        channels = field.reshape(-1, height, width)
        if field.is_complex():
            channels = torch.cat((channels.real, channels.imag), dim=0)
        cropped = grid_sample(channels[None].to(sample_dtype), grid[None], align_corners=False)[0]
        if field.is_complex():
            cropped = torch.complex(*cropped.chunk(2, dim=0))
        return cropped.reshape(*field.shape[:-2], samples, samples).to(field.dtype), side_angstrom

    def _patch_indices(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origins, _ = self._position_components(idx)
        rows = origins[..., 0, None, None] + self._rows
        columns = origins[..., 1, None, None] + self._columns
        return rows, columns

    def _object_samples(
        self, idx: int | torch.Tensor, object_shape: Sequence[int]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], ...]:
        rows, columns = self._patch_indices(idx)
        return ((rows, columns, None),)

    def sample_object(self, object: torch.Tensor | nn.Module, idx: int | torch.Tensor) -> torch.Tensor:
        """Gather object patches with any slice or state axes preserved."""
        field = _field_tensor(object)
        samples = self._object_samples(idx, field.shape[-2:])
        spatial_first = field.movedim((-2, -1), (0, 1))
        rows, columns, weights = samples[0]
        patches = _scale_patch(spatial_first[rows, columns], weights)
        for row, column, weight in samples[1:]:
            patches = patches + _scale_patch(spatial_first[row, column], weight)
        # The broadcast index shape has two spatial axes after any scan axis.
        spatial_start = rows.ndim - 2
        return patches.movedim((spatial_start, spatial_start + 1), (-2, -1))

    def place_probe(self, probe: torch.Tensor | nn.Module, idx: int | torch.Tensor) -> torch.Tensor:
        """Apply each position's fractional shift across its probe modes."""
        wave = _field_tensor(probe)
        _, shifts = self._position_components(idx)
        return self._shift_probe(wave, shifts, wave.ndim - 2)

    def unplace_probe(self, waves: torch.Tensor, idx: int | torch.Tensor) -> torch.Tensor:
        """Shift position-specific waves back to the shared probe grid."""
        _, shifts = self._position_components(idx)
        scan_dims = shifts.ndim - 1
        return self._shift_probe(waves, -shifts, waves.ndim - scan_dims - 2)

    def _shift_probe(self, wave: torch.Tensor, shifts: torch.Tensor, mode_dims: int) -> torch.Tensor:
        shifts = shifts.real.to(wave.real.dtype)
        # Broadcast the same shift across all leading axes of the probe.
        mode_axes = (1,) * mode_dims
        shifts = shifts.reshape(*shifts.shape[:-1], *mode_axes, 2)
        phase = -math.tau * (
            shifts[..., 0, None, None] * self._frequency_y.real.to(wave.real.dtype)
            + shifts[..., 1, None, None] * self._frequency_x.real.to(wave.real.dtype)
        )
        return centered_ifft2(centered_fft2(wave) * torch.exp(1j * phase))

    @torch.no_grad()
    def add_to_object_(
        self,
        object: torch.Tensor,
        idx: int | torch.Tensor,
        delta: torch.Tensor,
        *,
        average_overlaps: bool = False,
    ) -> None:
        """Scatter patch corrections, optionally dividing by accumulated coverage."""
        samples = self._object_samples(idx, object.shape[-2:])
        rows, columns, _ = samples[0]
        spatial_start = rows.ndim - 2
        values = delta.movedim((-2, -1), (spatial_start, spatial_start + 1))
        spatial_first = object.movedim((-2, -1), (0, 1))
        coverage = None
        if average_overlaps:
            coverage = object.real.new_zeros(object.shape[-2:])
            patch_shape = torch.broadcast_shapes(rows.shape, columns.shape)
            for rows, columns, weights in samples:
                contribution = coverage.new_ones(()) if weights is None else weights.to(coverage)
                coverage.index_put_((rows, columns), contribution.expand(patch_shape), accumulate=True)
            # Keep the adjoint's attenuation where a pixel has only fractional coverage.
            coverage.clamp_min_(1)

        for rows, columns, weights in samples:
            if coverage is not None:
                local_coverage = coverage[rows, columns]
                weights = local_coverage.reciprocal() if weights is None else weights / local_coverage
            spatial_first.index_put_((rows, columns), _scale_patch(values, weights), accumulate=True)
