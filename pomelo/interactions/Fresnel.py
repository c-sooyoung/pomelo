import math
from collections.abc import Sequence

import torch
from torch import nn

from ..utilities.fourier import centered_fft2, centered_ifft2


class Fresnel(nn.Module):
    """Propagate waves between parallel planes on a shared lateral grid.

    A small relative beam tilt in (y, x) milliradians shifts the wave envelope
    between planes. Positive tilt moves the wave toward larger grid indices.
    """

    def __init__(
        self,
        wave_shape: Sequence[int],
        pixel_size_angstrom: tuple[float, float],
        wavelength_angstrom: float,
        distance_angstrom: float,
        *,
        tilt_mrad: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        super().__init__()
        height, width = wave_shape
        dy, dx = pixel_size_angstrom
        ky = torch.fft.fftshift(torch.fft.fftfreq(height, d=dy, dtype=torch.float64))[:, None]
        kx = torch.fft.fftshift(torch.fft.fftfreq(width, d=dx, dtype=torch.float64))
        phase = -torch.pi * wavelength_angstrom * distance_angstrom * (ky.square() + kx.square())
        tilt_y, tilt_x = tilt_mrad
        shift_y = distance_angstrom * math.tan(tilt_y * 1e-3)
        shift_x = distance_angstrom * math.tan(tilt_x * 1e-3)
        phase -= 2 * torch.pi * (ky * shift_y + kx * shift_x)
        self.register_buffer("transfer_function", torch.exp(1j * phase))

    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        return self._propagate(waves, self.transfer_function)

    def adjoint(self, waves: torch.Tensor) -> torch.Tensor:
        return self._propagate(waves, self.transfer_function.conj())

    def _propagate(self, waves: torch.Tensor, transfer: torch.Tensor) -> torch.Tensor:
        spectrum = centered_fft2(waves)
        return centered_ifft2(spectrum * transfer.to(spectrum))
