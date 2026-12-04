import math
from collections.abc import Sequence

import torch
from torch import nn

from ..utilities.fourier import centered_fft2, centered_ifft2


def _field_tensor(field: torch.Tensor | nn.Module) -> torch.Tensor:
    return field() if isinstance(field, nn.Module) else field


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

    def _patch_indices(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origins, _ = self._position_components(idx)
        rows = origins[..., 0, None, None] + self._rows
        columns = origins[..., 1, None, None] + self._columns
        return rows, columns

    def sample_object(self, object: torch.Tensor | nn.Module, idx: int | torch.Tensor) -> torch.Tensor:
        """Gather object patches with any slice or state axes preserved."""
        rows, columns = self._patch_indices(idx)
        spatial_first = _field_tensor(object).movedim((-2, -1), (0, 1))
        patches = spatial_first[rows, columns]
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
        self, object: torch.Tensor | nn.Module, idx: int | torch.Tensor, delta: torch.Tensor
    ) -> None:
        """Scatter-add deltas with the sampled patch shape and object dtype."""
        if isinstance(object, nn.Module):
            raise TypeError("PatchGeometry write-back requires a tensor object")
        rows, columns = self._patch_indices(idx)
        spatial_start = rows.ndim - 2
        values = delta.movedim((-2, -1), (spatial_start, spatial_start + 1))
        spatial_first = object.movedim((-2, -1), (0, 1))
        spatial_first.index_put_((rows, columns), values, accumulate=True)
