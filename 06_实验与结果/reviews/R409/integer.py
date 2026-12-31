"""Separate reverse threshold decision using directed int64 arithmetic."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sealed import checked, domains, need
from floor89 import K, _stencil, _boxes, ordered, PAD

S = 2**26
A = 2**29
B = (S+99)//100
assert (120*S+B+4)*A < 2**63-1


def decide(z, low, high, target):
    need((z >= 0).all() and (z <= 120.).all() and (low >= 0).all() and
         (high <= 1).all() and (low <= high).all(), "integer input")
    ref = target*S
    lower = np.floor(ref).astype("int64")-B
    upper = np.ceil(ref).astype("int64")+B
    top = np.zeros_like(lower)
    bottom = np.zeros_like(upper)
    for step in reversed(range(len(z))):
        x = z[step]*S
        l = np.floor(low[step]*A).astype("int64")
        h = np.ceil(high[step]*A).astype("int64")
        gap = np.ceil(x).astype("int64")-lower-top
        top -= ((-gap*np.where(gap > 0, h, l)) >> 29)
        gap = np.floor(x).astype("int64")-upper-bottom
        bottom += ((gap*np.where(gap < 0, h, l)) >> 29)
    return top < -1, bottom > 1


def audit(root, role):
    depth, target, read, old, info = checked(root, role)
    masks = domains(target, old)
    need(info["max_sd_before_px"] < .999999 and info["max_axis_after_px"] < 8/3-1e-6,
         "restricted model")
    for model in ("global", "unit", "registered"):
        stencil = _stencil(model)
        extra = ()
        if model == "global":
            order = np.argsort(depth.ravel(), kind="stable")
            extra = np.r_[order[:K], order[-K:]]
        counts = np.zeros((6, depth.size), dtype=bool)
        for s in range(0, depth.size, 4096):
            idx = np.arange(s, min(s+4096, depth.size))
            z, l, h = _boxes(depth, idx, stencil, extra)
            ref = target.ravel()[idx]
            a, b = decide(z, l, h, ref)
            lo, hi = ordered(z, l, h)
            x, y = hi+PAD < ref-.0100000001, lo-PAD > ref+.0100000001
            counts[:, idx] = a, b, x & ~a, y & ~b, a & ~x, b & ~y
        forced = counts[:2].any(axis=0).reshape(target.shape)
        need(not (forced & (np.abs(read-target) <= .010)).any(), "readout")
        print(role, model, counts.sum(axis=1).tolist(),
              *(int((forced & mask).sum()) for mask in masks.values()), flush=True)


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("role", choices=("free", "no_anchor"))
    p = arg.parse_args()
    audit(p.root, p.role)
