"""E020 method-side adapter. E014 field whitelist and method order, EIMMARTA IDs."""
from types import FunctionType
from next_sim import handoff as prior

PIDS = ("M1098408548RC", "M1098422839RC")
METHODS = prior.METHODS
_inputs = FunctionType(prior.inputs.__code__, dict(prior.inputs.__globals__, PIDS=PIDS), "inputs")


def inputs(image, jp):
    if (jp.PIDS, jp.METHODS, jp.N, jp.SPACING) != (PIDS, METHODS, 129, 1.5):
        raise ValueError("not the E020 ten-method interface")
    return _inputs(image, jp)
