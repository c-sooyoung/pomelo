from collections.abc import Iterable

import torch

from .Constraint import Constraint


class ProbeNormalization(Constraint):
    """Set the total probe power across all modes to a measured intensity."""

    def __init__(
        self,
        mean_intensity: float | torch.Tensor,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        super().__init__(sweeps=sweeps, after_batch=after_batch)
        self.register_buffer("target_norm", torch.as_tensor(mean_intensity).detach().sqrt())

    @classmethod
    def from_cbed(
        cls,
        cbed: torch.Tensor,
        *,
        sweeps: Iterable[int] | None,
        mask: torch.Tensor | None = None,
        gain: float | torch.Tensor | None = None,
        after_batch: bool = False,
    ) -> "ProbeNormalization":
        """Average the integrated valid intensity after accounting for detector gain."""
        total = cbed.new_zeros((), dtype=torch.float64)
        if mask is not None:
            mask = torch.broadcast_to(mask.to(device=cbed.device, dtype=torch.bool), cbed.shape)
        if gain is not None:
            gain = torch.as_tensor(gain, device=total.device, dtype=total.dtype)
        # Reduce scan rows so normalization needs no second full CBED stack.
        for row_index, row in enumerate(cbed.detach()):
            intensity = row.to(total).clamp_min(0)
            if gain is not None:
                intensity.div_(gain)
            if mask is not None:
                intensity.masked_fill_(~mask[row_index], 0)
            total += intensity.sum()
        return cls(total / (cbed.shape[0] * cbed.shape[1]), sweeps=sweeps, after_batch=after_batch)

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(probe)
        return (probe / norm.clamp_min(torch.finfo(norm.dtype).tiny)) * self.target_norm.to(norm)
