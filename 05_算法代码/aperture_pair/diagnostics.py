"""Bind E020 diagnostics to this package's core only."""
from .bindings import _copy
from .solver import _production
from eimmart_pair import diagnostics as _base

check_projection = _copy(_base.check_projection, _production=_production)
motion_errors = _copy(_base.motion_errors, _production=_production)
