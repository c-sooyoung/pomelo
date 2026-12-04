import torch
from torch import nn

from ..utilities.fourier import centered_fft2, centered_ifft2


class FarField(nn.Module):
    """An orthonormal FFT between centered wave and detector grids."""

    is_unitary = True

    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        return centered_fft2(waves)

    def inverse(self, waves: torch.Tensor) -> torch.Tensor:
        return centered_ifft2(waves)

    def adjoint(self, waves: torch.Tensor) -> torch.Tensor:
        return self.inverse(waves)
