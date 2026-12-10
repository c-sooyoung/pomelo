from collections.abc import Iterable, Sequence

import torch

from .Constraint import Constraint


class RealSpaceProbeSupport(Constraint):
    """Multiply each complex probe mode by a centered real-space mask."""

    def __init__(
        self,
        probe_shape: Sequence[int],
        pixel_size_angstrom: tuple[float, float],
        radius_angstrom: float,
        taper_width_angstrom: float = 0.0,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        """Begin the cosine taper at the radius. A zero width gives a hard disk."""
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        if radius_angstrom < 0 or taper_width_angstrom < 0:
            raise ValueError("The support radius and taper width must be nonnegative")

        height, width = probe_shape[-2:]
        dy, dx = pixel_size_angstrom
        y = (torch.arange(height) - height // 2)[:, None] * dy
        x = (torch.arange(width) - width // 2) * dx
        radius = torch.hypot(y, x)
        if taper_width_angstrom == 0:
            mask = radius <= radius_angstrom
        else:
            rolloff = ((radius - radius_angstrom) / taper_width_angstrom).clamp(0, 1)
            mask = 0.5 * (1 + torch.cos(torch.pi * rolloff))
        self.register_buffer("mask", mask)

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        return probe * self.mask.to(probe.real)
