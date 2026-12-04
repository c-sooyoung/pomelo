import math
from collections.abc import Sequence

import torch

from .PatchGeometry import PatchGeometry


class RasterGeometry(PatchGeometry):
    def __init__(
        self,
        scan_shape: tuple[int, int],
        patch_shape: Sequence[int],
        pixel_size_angstrom: tuple[float, float],
        scan_step_angstrom: float,
        rotation_deg: float,
        padding_px: int = 0,
    ) -> None:
        ny, nx = scan_shape
        pixel_y, pixel_x = pixel_size_angstrom
        scan_y, scan_x = torch.meshgrid(
            torch.arange(ny, dtype=torch.float64) * scan_step_angstrom,
            torch.arange(nx, dtype=torch.float64) * scan_step_angstrom,
            indexing="ij",
        )
        theta = math.radians(rotation_deg)
        cos_theta, sin_theta = math.cos(theta), math.sin(theta)
        # Rotate in real-space units, then convert each axis to object pixels.
        positions = torch.stack(
            (
                (scan_x * sin_theta + scan_y * cos_theta) / pixel_y,
                (scan_x * cos_theta - scan_y * sin_theta) / pixel_x,
            ),
            dim=-1,
        ).reshape(-1, 2)
        positions = positions - positions.amin(dim=0) + padding_px
        super().__init__(positions, patch_shape)

        self.scan_shape = scan_shape
        height, width = self.patch_shape
        last_y, last_x = positions.ceil().long().amax(dim=0).tolist()
        self.object_shape = (last_y + height + padding_px, last_x + width + padding_px)
