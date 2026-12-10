from collections.abc import Callable, Iterable
from operator import index

import torch
from torch import nn


TensorConstraint = Callable[[torch.Tensor], torch.Tensor]


class Constraint(nn.Module):
    """Apply a tensor operation on sweeps counted locally within solve().

    Sweep 0 is before fitting. Positive sweep numbers default to the end
    of the sweep. Set after_batch=True to apply after each batch in the
    selected sweeps. sweeps=None selects every sweep.
    Subclasses supply the operation in forward().
    """

    def __init__(
        self,
        constraint: TensorConstraint | None = None,
        *,
        sweeps: Iterable[int] | None,
        after_batch: bool = False,
    ) -> None:
        super().__init__()
        self.constraint = constraint
        self.sweeps = sweeps if sweeps is None or isinstance(sweeps, range) else frozenset(map(index, sweeps))
        self.after_batch = after_batch

    def applies_at(self, sweep: int, *, after_batch: bool = False) -> bool:
        if self.sweeps is not None and sweep not in self.sweeps:
            return False
        return not after_batch if sweep == 0 else after_batch == self.after_batch

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        if self.constraint is None:
            raise NotImplementedError("Supply a tensor operation or implement forward()")
        return self.constraint(field)

    @torch.no_grad()
    def apply_(self, field: torch.Tensor | nn.Module, sweep: int | None = None, *, after_batch: bool = False) -> None:
        if sweep is None or self.applies_at(sweep, after_batch=after_batch):
            if isinstance(field, nn.Module):
                raise TypeError("In-place constraints require a tensor-backed field")
            self.to(device=field.device)
            field.copy_(self(field))
