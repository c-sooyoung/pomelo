from collections.abc import Sequence

import torch
from torch import nn

from ..utilities.fourier import centered_fft2, centered_ifft2


class Fresnel(nn.Module):
    """Propagate waves between parallel planes on a shared lateral grid."""

    def __init__(
        self,
        wave_shape: Sequence[int],
        pixel_size_angstrom: tuple[float, float],
        wavelength_angstrom: float,
        distance_angstrom: float,
    ) -> None:
        super().__init__()
        height, width = wave_shape
        dy, dx = pixel_size_angstrom
        ky = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy, dtype=torch.float64))[:, None]
        kx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx, dtype=torch.float64))
        phase = -torch.pi * wavelength_angstrom * distance_angstrom * (ky.square() + kx.square())
        self.register_buffer("transfer_function", torch.exp(1j * phase))

    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        return self._propagate(waves, self.transfer_function)

    def adjoint(self, waves: torch.Tensor) -> torch.Tensor:
        return self._propagate(waves, self.transfer_function.conj())

    def _propagate(self, waves: torch.Tensor, transfer: torch.Tensor) -> torch.Tensor:
        spectrum = centered_fft2(waves)
        return centered_ifft2(spectrum * transfer.to(spectrum))
