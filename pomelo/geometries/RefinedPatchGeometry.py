import math
from collections.abc import Sequence

import torch
from torch import nn

from .PatchGeometry import PatchGeometry


class RefinedPatchGeometry(PatchGeometry):
    def __init__(
        self,
        positions_px: torch.Tensor,
        patch_shape: Sequence[int],
        max_subpixel_px: float = 0.5,
        max_drift_px: float = 16.0,
    ) -> None:
        padding = math.ceil(max_subpixel_px + max_drift_px)
        super().__init__(positions_px + padding, patch_shape)
        self.object_shape = tuple(size + padding for size in self.object_shape)
        self.max_subpixel_px = max_subpixel_px
        self.max_drift_px = max_drift_px
        shifts = self.fractional_shifts
        self.subpixel_offsets = nn.Parameter(torch.zeros_like(shifts))
        self.drift_speed = nn.Parameter(shifts.new_zeros(2))
        scan_index = torch.arange(len(shifts), dtype=shifts.dtype, device=shifts.device)
        self.register_buffer("_scan_index_fraction", scan_index / max(len(shifts) - 1, 1), persistent=False)

    def _position_components(self, idx: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._scan_index(idx)
        origins, fractional = self.patch_origins[idx], self.fractional_shifts[idx].real
        subpixel = self.subpixel_offsets[idx].real.clamp(-self.max_subpixel_px, self.max_subpixel_px)
        drift_speed = self.drift_speed.real.clamp(-self.max_drift_px, self.max_drift_px)
        drift = drift_speed * self._scan_index_fraction[idx].real[..., None]
        adjusted = fractional + subpixel + drift
        whole_pixels = adjusted.floor().long()
        return origins + whole_pixels, adjusted - whole_pixels
