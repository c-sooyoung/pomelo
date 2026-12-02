import torch
from torch.nn.functional import pad


@torch.no_grad()
def illuminated_square_roi(
    illumination: torch.Tensor,
    min_illumination: float = 0.5,
    *,
    center: tuple[float, float] | torch.Tensor | None = None,
) -> tuple[slice, slice]:
    """Return ``(y, x)`` slices for the largest well-illuminated square.

    Pass a 2D illumination map. Every pixel in the square must reach at least
    ``min_illumination`` times the peak. Among squares of the same size,
    choose the one nearest ``center`` in ``(y, x)`` pixels. The map center is
    the default.
    """
    if not 0 < min_illumination <= 1:
        raise ValueError("min_illumination must be in (0, 1]")
    if not isinstance(illumination, torch.Tensor) or illumination.ndim != 2 or illumination.numel() == 0:
        raise ValueError("illumination must be a nonempty 2D tensor")

    illumination = illumination.detach().cpu()
    if illumination.is_complex() or not torch.isfinite(illumination).all() or (illumination < 0).any():
        raise ValueError("illumination must contain finite non-negative values")
    peak = illumination.max()
    if peak <= 0:
        raise ValueError("illumination must have a positive peak")
    supported = illumination >= min_illumination * peak
    height, width = illumination.shape
    if center is None:
        center = ((height - 1) / 2, (width - 1) / 2)
    center = torch.as_tensor(center, device="cpu")
    if center.shape != (2,) or center.is_complex() or not torch.isfinite(center).all():
        raise ValueError("center must contain two finite coordinates in (y, x) order")

    # A summed-area table counts supported pixels in every candidate square.
    counts = pad(supported.cumsum(0).cumsum(1), (1, 0, 1, 0))

    def square_counts(side: int) -> torch.Tensor:
        return (
            counts[side:, side:] - counts[:-side, side:]
            - counts[side:, :-side] + counts[:-side, :-side]
        )

    low, high = 1, min(height, width)
    while low < high:
        side = (low + high + 1) // 2
        if (square_counts(side) == side**2).any():
            low = side
        else:
            high = side - 1

    side = low
    starts = (square_counts(side) == side**2).nonzero()
    distances = (starts + (side - 1) / 2 - center).square().sum(1)
    y, x = starts[distances.argmin()].tolist()
    return slice(y, y + side), slice(x, x + side)
