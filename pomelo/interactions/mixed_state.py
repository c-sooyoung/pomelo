import torch


def apply_object_to_probe_modes(patches: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
    return patches.unsqueeze(-3) * probes
