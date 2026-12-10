import math
from operator import index
from typing import Literal

import torch

# Keep the original utility import available for notebooks.
from ..interactions.mixed_state import apply_object_to_probe_modes as apply_object_to_probe_modes
from .fourier import centered_fft2, centered_ifft2


_SECONDARY_POWER_FRACTION = 0.05


@torch.no_grad()
def initial_probe_modes(
    probe: torch.Tensor,
    num_modes: int,
    *,
    method: Literal["random", "hermite_gaussian"] = "random",
) -> torch.Tensor:
    """Seed (mode, y, x) probe modes while preserving total probe power.

    The original probe supplies the primary mode. Additional modes share
    5% of the initial power. ``random`` modulates the pupil with noise.
    ``hermite_gaussian`` uses orthogonal polynomial modes with the input
    pupil as their envelope, a sampled analogue of Hermite–Gaussian modes.
    """
    num_modes = index(num_modes)
    if num_modes < 1:
        raise ValueError("num_modes must be positive")
    if probe.ndim != 2:
        raise ValueError("the initial probe must be a 2D wave")
    if method not in ("random", "hermite_gaussian"):
        raise ValueError(f"unknown probe mode initialization method {method!r}")
    if num_modes == 1:
        return probe.detach().unsqueeze(0)

    probe_norm = torch.linalg.vector_norm(probe)
    if not torch.isfinite(probe_norm) or probe_norm <= 0:
        raise ValueError("the initial probe must have finite, positive power")
    pupil = centered_fft2(probe)
    if method == "random":
        noise = torch.randn((num_modes - 1, *probe.shape), dtype=probe.dtype, device=probe.device)
        secondary_pupils = pupil * noise
    else:
        secondary_pupils = _hermite_pupil_modes(pupil, num_modes)

    secondary = centered_ifft2(secondary_pupils)
    secondary /= torch.linalg.vector_norm(secondary, dim=(-2, -1), keepdim=True)
    secondary *= probe_norm * math.sqrt(_SECONDARY_POWER_FRACTION / (num_modes - 1))
    primary = probe.unsqueeze(0) * math.sqrt(1 - _SECONDARY_POWER_FRACTION)
    return torch.cat((primary, secondary))


def _pupil_coordinate(support: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    coordinate = torch.arange(support.numel(), dtype=dtype, device=support.device)
    illuminated = coordinate[support]
    center = illuminated.mean()
    scale = (illuminated - center).abs().amax().clamp_min(1)
    return ((coordinate - center) / scale).clamp(-1, 1)


def _hermite_pupil_modes(pupil: torch.Tensor, num_modes: int) -> torch.Tensor:
    amplitude = pupil.abs()
    epsilon = torch.finfo(amplitude.dtype).eps
    # Exclude FFT roundoff at the aperture boundary before normalizing the modes.
    support = amplitude > epsilon * amplitude.amax()
    if support.count_nonzero() < num_modes:
        raise ValueError("num_modes exceeds the number of illuminated pupil pixels")

    pupil = pupil.masked_fill(~support, 0)
    pupil /= torch.linalg.vector_norm(pupil)
    y = _pupil_coordinate(support.any(dim=1), amplitude.dtype)[:, None]
    x = _pupil_coordinate(support.any(dim=0), amplitude.dtype)
    height, width = pupil.shape
    modes = [pupil.flatten()]
    for order in range(1, num_modes):
        for y_order in range(order + 1):
            x_order = order - y_order
            if y_order >= height or x_order >= width:
                continue
            candidate = (pupil * y.pow(y_order) * x.pow(x_order)).flatten()
            basis = torch.stack(modes, dim=1)
            # A second projection removes roundoff from nearly dependent patterns.
            for _ in range(2):
                candidate -= basis @ (basis.mH @ candidate)
            norm = torch.linalg.vector_norm(candidate)
            if norm <= epsilon:
                continue
            modes.append(candidate / norm)
            if len(modes) == num_modes:
                return torch.stack(modes[1:]).reshape(-1, height, width)

    raise ValueError("the pupil does not support the requested number of orthogonal modes")


def _apply_gain(values: torch.Tensor, gain: float | torch.Tensor | None) -> torch.Tensor:
    if gain is None:
        return values
    return values * (gain.to(values) if isinstance(gain, torch.Tensor) else gain)


def intensity(waves: torch.Tensor, *, gain: float | torch.Tensor | None = None) -> torch.Tensor:
    """Read a single detector wave with an optional intensity gain."""
    return _apply_gain(waves.abs().square(), gain)


def incoherent_intensity(
    waves: torch.Tensor, *, gain: float | torch.Tensor | None = None
) -> torch.Tensor:
    """Sum detector intensities over the mode axis before (y, x) and apply gain."""
    return _apply_gain(waves.abs().square().sum(dim=-3), gain)
