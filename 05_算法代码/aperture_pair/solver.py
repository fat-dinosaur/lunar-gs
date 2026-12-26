"""E020 API and unchanged methods inside an independently constructed E022 solver."""
from functools import lru_cache

from .bindings import _copy, bind_dense
from eimmart_pair import solver as _base
from eimmart_pair.solver import Identity, native_strips, _extend


class Solver(_base.Solver):
    __init__ = _copy(_base.Solver.__init__, bind_dense=bind_dense)


@lru_cache(None)
def _production():
    from .target import load
    return Solver(*load())


solve_pair = _copy(_base.solve_pair, _production=_production)
build_views = _copy(_base.build_views, _production=_production)
sparse_witness = _copy(_base.sparse_witness, _production=_production)
independent_route = _copy(_base.independent_route, sparse_witness=sparse_witness)
