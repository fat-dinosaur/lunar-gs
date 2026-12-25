"""Independent geometry comparisons. Neither function is used by solve_pair."""
from .bindings import METHODS, SIX, diagnostic_functions
from .solver import _production


def check_projection(views):
    return _production().diagnostics.check_projection(views)


def motion_errors(views, maps, *, six_only=False):
    if not maps:
        return {}
    solver = _production()
    if six_only:
        maps = dict(maps, common=maps["common6"])
    fn = diagnostic_functions(solver.core, SIX if six_only else METHODS)
    return fn.motion_errors(views, maps)
