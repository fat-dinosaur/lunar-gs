"""Anonymous E024 estimator. Only immutable geometry and its shortest paths are cached."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from paired_batch.public import require, encode
from shape_evidence.outer import _inverse
from shape_evidence.support import inputs
from certified_patch import scan, T
import geometry68 as graph

METHODS = ("soft", "shift_fixed", "shift")
BOXES = ("lower", "upper", "zero_lower", "zero_upper")
MAPS = ("initial", *BOXES, *METHODS)
require(T == graph.T == 256, "scan ticks")


def ticks(height, bound=4):
    require(type(height) is np.ndarray and height.shape == (33, 33)
            and height.dtype == np.float64 and np.isfinite(height).all()
            and abs(height).max() <= bound and (height*T == np.rint(height*T)).all(), "invalid heights")
    return (height.ravel()*T).astype(np.int32)


@dataclass
class Result:
    maps: dict
    branches: dict
    linked: object
    zero: object
    gaps: list


def infer(codes, initial):
    """Same anonymous function for strong, weak and constant images."""
    z = ticks(initial)
    _, tight = _inverse()(codes)
    linked = scan(*tight, shift_m=("1/16", "1/16"))
    zero = scan(*tight, cap_m=5)
    require(not linked.empty and not zero.empty, "empty necessary scan")
    lo, hi = linked.envelope_m()
    a, b = zero.envelope_m()
    inputs(initial, lo, hi)  # verify the plane and the original absolute-height contract
    gaps = [(33*y+x, p[1]-int(z[33*y+x]), q[0]-int(z[33*y+x]))
            for y, row in enumerate(linked.rows) for x, slots in enumerate(row)
            for p, q in zip(slots, slots[1:])]
    old, holes = graph.hulls(ticks(lo)-z, ticks(hi)-z, gaps)
    shared = graph.coupled(holes, ticks(a, 5)-z-4, ticks(b, 5)-z+4)
    require(old and holes and shared, "empty shape support")
    v = graph.movement(z, old)
    u = graph.movement(z, shared)
    require(np.all(np.where(v > 0, u >= v, np.where(v < 0, u <= v, True))), "point regression")
    original = (z+v).reshape(33, 33)/T
    maps = dict(initial=initial, lower=lo, upper=hi, zero_lower=a, zero_upper=b,
                soft=original, shift_fixed=original.copy(), shift=(z+u).reshape(33, 33)/T)
    return Result(maps, {"soft": old, "holes": holes, "shift": shared}, linked, zero, gaps)


def support_hash(branches):
    """Raw, fixed-shape, canonical little-endian signed tick vectors in branch order."""
    h = sha256()
    for b in branches:
        h.update(encode(b.key))
        for field in (b.a, b.c, b.low, b.high):
            h.update(np.asarray(field, dtype="<i4").tobytes())
    return h.hexdigest()


def certificate(result):
    data = {}
    z = ticks(result.maps["initial"])
    for name in METHODS:
        branches = result.branches["soft" if name == "soft" else "shift"]
        v = ticks(result.maps[name])-z
        q, key, _ = graph.worst(v, branches)
        data[name] = dict(caps=[[*b.key, b.cap()] for b in branches], worst=list(key),
                          fraction=list(q.as_integer_ratio()))
    return dict(schema="E024.cert.1", unit=T, methods=data,
                domains={k: dict(n=len(b), sha256=support_hash(b)) for k, b in result.branches.items()},
                linked_sha256=sha256(encode(result.linked.rows)).hexdigest(),
                zero_sha256=sha256(encode(result.zero.rows)).hexdigest(), n_gaps=len(result.gaps))
