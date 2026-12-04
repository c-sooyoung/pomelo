from collections.abc import Sequence

import torch


def random_transmission(shape: Sequence[int]) -> torch.Tensor:
    return torch.rand(tuple(shape), dtype=torch.complex64)
