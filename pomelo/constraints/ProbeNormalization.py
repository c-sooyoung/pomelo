import torch
from torch import nn


class ProbeNormalization(nn.Module):
    """Set the total probe power across all modes to a measured intensity."""

    def __init__(self, mean_intensity: float | torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("target_norm", torch.as_tensor(mean_intensity).detach().sqrt())

    @classmethod
    def from_cbed(cls, cbed: torch.Tensor, *, is_amplitude: bool = False) -> "ProbeNormalization":
        """Use the mean integrated intensity of the diffraction patterns."""
        total = cbed.new_zeros((), dtype=torch.float64)
        # Reduce scan rows so normalization needs no second full CBED stack.
        for row in cbed.detach():
            intensity = row.to(total).clamp_min(0)
            if is_amplitude:
                intensity.square_()
            total += intensity.sum()
        return cls(total / (cbed.shape[0] * cbed.shape[1]))

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(probe)
        return (probe / norm.clamp_min(torch.finfo(norm.dtype).tiny)) * self.target_norm.to(norm)

    @torch.no_grad()
    def apply_(self, probe: torch.Tensor) -> None:
        probe.copy_(self(probe))
