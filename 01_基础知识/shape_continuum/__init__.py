"""Conditional continuous shape priors. No registered template or truth lookup."""
from dataclasses import dataclass
import numpy as np
from shape_evidence import solve
from shape_evidence.support import (Support, check, inputs, SIGNS, J)
from .kernel import FAMILIES, SUPPLEMENT, BOUNDARY, CROPS, EXPAND, D2, graph, close

__all__ = ["estimate", "estimate_codes", "FAMILIES", "SUPPLEMENT"]


@dataclass
class Block:
    sign: int
    kind: str
    centers: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def branches(z, lower, upper, family):
    """Yield compact, exact endpoint fields in signed-amplitude coordinates."""
    if family not in FAMILIES and family not in SUPPLEMENT:
        raise ValueError("unknown continuous family")
    for sign in SIGNS:
        a, b = (lower-z, upper-z) if sign == 1 else (z-upper, z-lower)
        if (b < 0).any():
            continue
        a = np.maximum(a, 0)
        # A nonzero lower anchor outside the support excludes the whole branch.
        l = a.ravel()[CROPS]
        keep = np.flatnonzero((l[:, ~BOUNDARY] > 0).sum(1) == np.count_nonzero(a))
        if not len(keep):
            continue
        l = l[keep]
        h = b.ravel()[CROPS[keep]]
        h[:, BOUNDARY] = 0
        for kind in FAMILIES.get(family, (family,)):
            model = graph(kind)
            lo = -close(-l, model, True)
            hi = close(h, model, False)
            valid = (lo <= hi).all(1)
            if valid.any():
                yield Block(sign, kind, keep[valid], lo[valid], hi[valid])


def aggregate(blocks):
    """Take per-branch paired differences before union. Never mix endpoints across centers."""
    parts, caps = [], {}
    for block in blocks:
        idx = block.centers
        lookup = EXPAND[idx]
        rows = np.arange(len(idx))[:, None, None]
        a, b = block.lower[rows, lookup], block.upper[rows, lookup]
        model = graph(block.kind)
        dl = np.maximum(a[:, :, J]-b[:, :, [16]], -model.to_center[idx])
        dh = np.minimum(b[:, :, J]-a[:, :, [16]], model.to_leaf[idx])
        sign = block.sign
        for k, height in zip(idx, block.upper[:, D2 <= 4].sum(1)):
            key = sign, int(k)
            caps[key] = max(caps.get(key, 0), int(height))
        if sign < 0:
            a, b, dl, dh = -b, -a, -dh, -dl
        parts.append((a.min(0), b.max(0), dl.min(0), dh.max(0)))
    check(bool(parts), "no compatible continuous shape")
    return Support(*(f(x, axis=0) for f, x in zip((np.min, np.max, np.min, np.max),
                                                zip(*parts))), caps)


def estimate(initial_m, lower, upper, *, family="trend"):
    """Use only when E016 input coverage and the chosen continuous prior are established."""
    z, a, b = inputs(initial_m, lower, upper)
    return solve(z, aggregate(branches(z, a, b, family)), family)


def estimate_codes(codes, initial_m, *, family="trend"):
    from shape_evidence.outer import outer
    return estimate(initial_m, *outer(codes).envelope_m(), family=family)
