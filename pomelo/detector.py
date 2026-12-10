import math

import torch
from torch import nn
from torch.nn import functional as F

from .utilities.fourier import centered_fft2, centered_ifft2
from .utilities.mixed_state import _apply_gain, incoherent_intensity, intensity


class FarFieldDetector(nn.Module):
    """Map exit waves to a centered detector and apply square-law detection.

    Set `mode_axis` to the incoherent mode axis, usually -3. Use `None`
    for a single wave per position. Gain can be a scalar or a detector map.
    `blur_sigma_px` is the Gaussian standard deviation in detector pixels.
    """

    is_unitary = True
    gain: torch.Tensor | None

    def __init__(
        self,
        *,
        mode_axis: int | None = None,
        gain: float | torch.Tensor | None = None,
        blur_sigma_px: float = 0.0,
    ) -> None:
        super().__init__()
        self.mode_axis = mode_axis
        if gain is not None and not isinstance(gain, torch.Tensor):
            gain = torch.tensor(gain, dtype=torch.float64)
        self.register_buffer("gain", gain)
        if blur_sigma_px < 0 or not math.isfinite(blur_sigma_px):
            raise ValueError("blur_sigma_px must be finite and nonnegative")
        kernel = None
        if blur_sigma_px > 0:
            radius = math.ceil(5 * blur_sigma_px)
            offsets = torch.arange(-radius, radius + 1, dtype=torch.float64)
            weights = torch.exp(-0.5 * (offsets / blur_sigma_px).square())
            kernel = (weights / weights.sum()).reshape(1, 1, 1, -1)
        self.register_buffer("blur_kernel", kernel)

    def forward(self, exit_waves: torch.Tensor) -> torch.Tensor:
        return centered_fft2(exit_waves)

    def intensity(self, detector_waves: torch.Tensor) -> torch.Tensor:
        if self.mode_axis is None:
            predicted = intensity(detector_waves)
        else:
            predicted = incoherent_intensity(detector_waves.movedim(self.mode_axis, -3))
        return _apply_gain(self.blur_intensity(predicted), self.gain)

    def blur_intensity(self, values: torch.Tensor) -> torch.Tensor:
        """Convolve the last two axes with a symmetric, zero-padded Gaussian."""
        if self.blur_kernel is None:
            return values
        kernel = self.blur_kernel.to(values)
        radius = kernel.shape[-1] // 2
        patterns = values.reshape(-1, 1, *values.shape[-2:])
        rows = F.conv2d(patterns, kernel, padding=(0, radius))
        return F.conv2d(rows, kernel.mT, padding=(radius, 0)).reshape_as(values)

    def inverse(self, detector_waves: torch.Tensor) -> torch.Tensor:
        return centered_ifft2(detector_waves)

    def adjoint(self, detector_waves: torch.Tensor) -> torch.Tensor:
        return self.inverse(detector_waves)
