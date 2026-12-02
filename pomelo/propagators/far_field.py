import torch
from torch import nn


_SPATIAL_AXES = (-2, -1)


def _centered_fft2(wave: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.fft2(torch.fft.ifftshift(wave, dim=_SPATIAL_AXES), norm="ortho")
    return torch.fft.fftshift(spectrum, dim=_SPATIAL_AXES)


def _centered_ifft2(spectrum: torch.Tensor) -> torch.Tensor:
    wave = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=_SPATIAL_AXES), norm="ortho")
    return torch.fft.fftshift(wave, dim=_SPATIAL_AXES)


class FarField(nn.Module):
    """An orthonormal FFT between centered wave and detector grids."""

    is_unitary = True

    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        return _centered_fft2(waves)

    def inverse(self, waves: torch.Tensor) -> torch.Tensor:
        return _centered_ifft2(waves)

    def adjoint(self, waves: torch.Tensor) -> torch.Tensor:
        return self.inverse(waves)
