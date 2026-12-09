import math
from collections.abc import Sequence

import torch
from torch import nn


class MissingWedgeRegularization(nn.Module):
    """Fold_slice-style Fourier regularization of a weak-phase slice stack.

    The mask uses cycles per pixel along each axis. Phase is read directly
    from the complex field, so the slice phases should be free of wraps.
    An optional (y, x) weight tapers the phase correction near scan edges.
    """

    def __init__(
        self,
        object_shape: Sequence[int],
        beta: float,
        *,
        phase_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        depth, height, width = object_shape
        kz = torch.fft.fftfreq(depth)[:, None, None]
        ky = torch.fft.fftfreq(height)[:, None]
        kx = torch.fft.fftfreq(width)
        lateral_sq = ky.square() + kx.square()
        slope_sq = (beta * kz).square() / (lateral_sq + 1e-3)
        weight = (1 - 2 / math.pi * slope_sq.atan()) * (-lateral_sq).exp()
        self.register_buffer("frequency_weight", weight)
        self.register_buffer("phase_weight", None if phase_weight is None else phase_weight.detach())

    def forward(self, object_field: torch.Tensor) -> torch.Tensor:
        amplitude = object_field.abs()
        phase = object_field.angle()
        # The same real, symmetric mask filters amplitude and phase independently.
        volume = torch.complex(amplitude, phase)
        filtered = torch.fft.ifftn(torch.fft.fftn(volume) * self.frequency_weight.to(amplitude))
        amplitude_correction = 0.1 + 0.9 * filtered.real - amplitude
        phase_correction = filtered.imag - phase
        if self.phase_weight is not None:
            phase_correction = phase_correction * self.phase_weight.to(phase)
        return object_field * (1 + amplitude_correction) * torch.exp(1j * phase_correction)
