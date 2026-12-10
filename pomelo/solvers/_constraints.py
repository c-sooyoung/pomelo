from collections.abc import Callable

from ..models.PtychoModel import PtychoModel


def constraint_updates(
    model: PtychoModel, *, update_object: bool, update_probe: bool,
) -> Callable[..., None]:
    constrain_object = getattr(model, "constrain_object_", None) if update_object else None
    constrain_probe = getattr(model, "constrain_probe_", None) if update_probe else None
    uses_field_constraints = isinstance(model, PtychoModel)

    def apply(sweep: int, *, after_batch: bool = False) -> None:
        if constrain_object is not None:
            if uses_field_constraints:
                constrain_object(sweep=sweep, after_batch=after_batch)
            elif not after_batch:
                constrain_object()
        if constrain_probe is not None:
            if uses_field_constraints:
                constrain_probe(sweep=sweep, after_batch=after_batch)
            elif sweep == 0 or after_batch:
                constrain_probe()

    return apply
