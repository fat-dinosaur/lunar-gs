"""Finite-budget extension. Never grants authorization on the basis of codes."""
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certified_patch import scan, shorten

N, Q = 33, 4096
S = 1 << 20


@dataclass(frozen=True)
class Budget:
    shift128: int = 8
    tv128: int = 0
    light: int = 0

    def __post_init__(self):
        for x, limit in ((self.shift128, 128), (self.tv128, 128), (self.light, Q)):
            if type(x) is not int or not 0 <= x <= limit:
                raise ValueError("bounded integer budgets required")

    @property
    def D(self):
        return F(self.shift128, 128)

    @property
    def E(self):
        return 1+Q*self.tv128//128+self.light


BUDGETS = {"base": Budget(), "translation": Budget(9),
           "psf": Budget(tv128=1), "light": Budget(light=64),
           "joint": Budget(9, 1, 64)}


def intervals(codes, budget):
    """24 simultaneous interval steps. The ghost bins remain unconstrained."""
    if (type(codes) is not np.ndarray or codes.dtype != np.int32 or
            codes.shape != (2, N, N) or codes.min() < 0 or codes.max() > Q):
        raise ValueError("int32 observation cube in [0,Q] required")
    if type(budget) is not Budget:
        raise TypeError("Budget required")
    c = codes.astype(np.int64)
    rhs_low, rhs_high = (8*S*(c+sign*budget.E) for sign in (-1, 1))
    low, high = np.zeros_like(c), np.full_like(c, Q*S)
    for _ in range(24):
        bottom = np.pad(low, ((0, 0), (0, 0), (1, 1)), constant_values=0)
        top = np.pad(high, ((0, 0), (0, 0), (1, 1)), constant_values=Q*S)
        low = np.maximum(low, (rhs_low-top[..., :-2]-top[..., 2:])//6)
        high = np.minimum(high, -((-rhs_high+bottom[..., :-2]+bottom[..., 2:])//6))
        if np.any(low > high):
            return None
    return low//S, -((-high)//S)


def outer_sets(codes, budget):
    pair = intervals(codes, budget)
    if pair is None:
        return None, None
    outer = scan(*pair, shift_m=(budget.D, budget.D))
    return (None if outer.empty else outer), pair


def guarded(codes, initial, proposal, budget, *, verified_contract=False):
    """Use only for a separately established physical contract and true-world membership."""
    if type(verified_contract) is not bool:
        raise TypeError("explicit Boolean required")
    for x in (initial, proposal):
        if (type(x) is not np.ndarray or x.shape != (N, N) or x.dtype != np.float64 or
                not np.isfinite(x).all()):
            raise ValueError("finite float64 [33,33] maps required")
    outer, _ = outer_sets(codes, budget)
    if outer is None:
        return initial.copy()
    return shorten(outer, initial, proposal, verified_nonempty=verified_contract)
