import torch
from torch import nn

from ..utilities.fourier import centered_fft2, centered_ifft2


class ProbeAperture(nn.Module):
    def __init__(self, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask.to(dtype=torch.bool))

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        pupil = centered_fft2(probe)
        return centered_ifft2(pupil * self.mask.to(device=probe.device))
