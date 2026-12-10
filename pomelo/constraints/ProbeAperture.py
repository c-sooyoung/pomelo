from collections.abc import Iterable, Sequence

import torch

from ..utilities.electron_calibration import electron_pixel_size_angstrom
from ..utilities.fourier import centered_fft2, centered_ifft2
from .Constraint import Constraint


class ProbeAperture(Constraint):
    def __init__(
        self,
        mask: torch.Tensor,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        self.register_buffer("mask", mask.to(dtype=torch.bool))

    @classmethod
    def from_bright_field_radius(
        cls,
        detector_shape: Sequence[int],
        rbf_px: float,
        alpha_mrad: float,
        wavelength_angstrom: float,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> "ProbeAperture":
        """Calibrate the reciprocal grid and use the pupil cutoff alpha / wavelength."""
        height, width = detector_shape
        dy, dx = electron_pixel_size_angstrom(detector_shape, wavelength_angstrom, alpha_mrad, rbf_px)
        ky = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy, dtype=torch.float64))[:, None]
        kx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx, dtype=torch.float64))
        cutoff = alpha_mrad * 1e-3 / wavelength_angstrom
        mask = ky.square() + kx.square() <= cutoff**2
        return cls(mask, sweeps=sweeps, after_batch=after_batch)

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        pupil = centered_fft2(probe)
        return centered_ifft2(pupil * self.mask.to(device=probe.device))
