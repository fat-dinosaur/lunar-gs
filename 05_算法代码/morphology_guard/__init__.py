"""E016. Exact protection for fixed linear combinations of bounded heights."""

from .core import Result, check_feasible, feasible_step, on_grid, protect, verify
from .geometry import contrast, grid_edges, rings

__all__ = [
    "Result", "check_feasible", "contrast", "feasible_step", "grid_edges", "on_grid", "protect",
    "rings", "verify",
]
