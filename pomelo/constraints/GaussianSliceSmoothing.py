import math
from collections.abc import Iterable

import torch
from torch.nn import functional as F

from .Constraint import Constraint


class GaussianSliceSmoothing(Constraint):
    def __init__(
        self,
        sigma_slices: float,
        strength: float = 0.1,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        if sigma_slices <= 0:
            raise ValueError("sigma_slices must be positive")
        self.strength = strength
        self.radius = math.ceil(3 * sigma_slices)
        offsets = torch.arange(-self.radius, self.radius + 1, dtype=torch.float64)
        weights = torch.exp(-0.5 * (offsets / sigma_slices).square())
        self.register_buffer("kernel", (weights / weights.sum()).reshape(1, 1, -1))

    def forward(self, object: torch.Tensor) -> torch.Tensor:
        if object.ndim != 3:
            raise ValueError("Gaussian slice smoothing expects (slice, y, x)")
        columns = object.flatten(1).T.unsqueeze(1)
        depth = object.shape[0]
        # Reflect at the slice edges so the blur preserves the sum along depth.
        indices = torch.arange(-self.radius, depth + self.radius, device=object.device)
        indices = indices.remainder(2 * depth)
        padded = columns.index_select(-1, torch.minimum(indices, 2 * depth - 1 - indices))
        smoothed = F.conv1d(padded, self.kernel.to(object)).squeeze(1).T.reshape_as(object)
        return object.lerp(smoothed, self.strength)
