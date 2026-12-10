from collections.abc import Iterable, Sequence

import torch

from ..utilities.fourier import centered_fft2, centered_ifft2
from .Constraint import Constraint


class ObjectLowPass(Constraint):
    """Apply a lateral cosine taper to each object slice in reciprocal space."""

    def __init__(
        self,
        object_shape: Sequence[int],
        pixel_size_angstrom: tuple[float, float],
        cutoff_inv_angstrom: float,
        taper_width_inv_angstrom: float,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        """Start the rolloff at cutoff and reach zero one taper width above it."""
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        if cutoff_inv_angstrom < 0 or taper_width_inv_angstrom <= 0:
            raise ValueError("The cutoff must be nonnegative and the taper width must be positive")
        height, width = object_shape[-2:]
        dy, dx = pixel_size_angstrom
        ky = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy))[:, None]
        kx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx))
        radius = torch.hypot(ky, kx)
        rolloff = ((radius - cutoff_inv_angstrom) / taper_width_inv_angstrom).clamp(0, 1)
        self.register_buffer("taper", 0.5 * (1 + torch.cos(torch.pi * rolloff)))

    def forward(self, object: torch.Tensor) -> torch.Tensor:
        spectrum = centered_fft2(object)
        filtered = centered_ifft2(spectrum * self.taper.to(spectrum.real))
        return filtered if object.is_complex() else filtered.real
