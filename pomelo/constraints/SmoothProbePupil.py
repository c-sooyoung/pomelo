from collections.abc import Iterable

import torch

from ..utilities.fourier import centered_fft2, centered_ifft2
from .Constraint import Constraint


class SmoothProbePupil(Constraint):
    """Fit smooth complex pupil corrections around a reference phase in radians."""

    def __init__(
        self,
        aperture: torch.Tensor,
        reference_phase: torch.Tensor,
        order: int = 6,
        strength: float = 1.0,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        if order < 0 or not 0 <= strength <= 1:
            raise ValueError("Pupil order must be nonnegative and strength must lie in [0, 1]")
        self.strength = strength
        height, width = aperture.shape
        rows, columns = torch.where(aperture.to(device=reference_phase.device, dtype=torch.bool))
        if rows.numel() < (order + 1) * (order + 2) // 2:
            raise ValueError("The aperture has too few samples for the pupil order")

        y = (rows - height // 2).to(torch.float64)
        x = (columns - width // 2).to(torch.float64)
        y = y / y.abs().amax().clamp_min(1)
        x = x / x.abs().amax().clamp_min(1)
        polynomials = torch.stack([
            y.pow(y_order) * x.pow(degree - y_order)
            for degree in range(order + 1)
            for y_order in range(degree + 1)
        ], dim=-1)
        basis, _ = torch.linalg.qr(polynomials)
        carrier = torch.exp(1j * reference_phase[rows, columns])
        self.register_buffer("support_indices", rows * width + columns)
        self.register_buffer("pupil_basis", basis.to(carrier) * carrier[:, None])

    @classmethod
    def from_defocus(
        cls,
        aperture: torch.Tensor,
        pixel_size_angstrom: tuple[float, float],
        wavelength_angstrom: float,
        defocus_angstrom: float,
        *,
        sweeps: Iterable[int] | None,
        order: int = 6,
        strength: float = 1.0,
        after_batch: bool = False,
    ) -> "SmoothProbePupil":
        height, width = aperture.shape
        dy, dx = pixel_size_angstrom
        ky = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy, device=aperture.device))[:, None]
        kx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx, device=aperture.device))
        phase = torch.pi * wavelength_angstrom * defocus_angstrom * (ky.square() + kx.square())
        return cls(aperture, phase, order, strength, sweeps=sweeps, after_batch=after_batch)

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        pupil = centered_fft2(probe).flatten(-2)
        indices = self.support_indices.to(pupil.device)
        inside = pupil.index_select(-1, indices)
        basis = self.pupil_basis.to(pupil)
        coefficients = inside @ basis.conj()
        fitted = coefficients @ basis.T
        projected = torch.zeros_like(pupil)
        projected.index_copy_(-1, indices, inside.lerp(fitted, self.strength))
        return centered_ifft2(projected.reshape_as(probe))
