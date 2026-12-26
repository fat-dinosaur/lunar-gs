"""R115 independent geometry and scene scores, arrays in metres, complete grids only."""
import json
from math import isfinite

import numpy as np

METHODS = ("raw", "plane", "gs_coarse", "wiener", "calibrated", "control", "guard",
           "nominal", "stress", "segment", "full", "no_phase")
FAMILIES = ("smooth", "crater", "rim", "rough")
REGIMES = ("nominal", "middle", "stress")
NUMERIC = ("h", "d", "gain_h", "gain_d", "inner_h", "inner_d", "a", "b", "c", "p", "l")
FLAGS = ("useful", "central", "shape", "worse", "amp_worse", "strict", "lossy", "action", "gap", "miss")


def require(ok, msg):
    if not ok:
        raise ValueError("R115 "+msg)


def grid(z):
    require(not np.ma.isMaskedArray(z), "masked grid")
    a = np.asarray(z)
    require(a.ndim in (2, 3) and a.shape[-2:] == (65, 65) and a.dtype.kind in "fiu"
            and np.isfinite(a).all(), "incomplete elevation array")
    return a.astype(float, copy=False)


# Distances in half metres. A valid smoothed edge is fixed by its midpoint.
_axis = 3*np.arange(-32, 33)
_y, _x = np.meshgrid(_axis, _axis, indexing="ij")
_Q = np.linalg.qr(np.column_stack((np.ones(4225), _x.ravel(), _y.ravel())))[0]
_B = sum(np.eye(63, 65, i) for i in range(3))/3
_D = _B[4:]-_B[:-4]
_DISK = (_y**2+_x**2 <= 48**2).ravel()
_mid = (np.abs(_axis) <= 3*29)
_box = (np.abs(_axis) <= 3*31)
_EDGE = np.concatenate([((u[:, None]**2+v**2) <= 48**2).ravel()
                        for u, v in ((_axis[_mid], _axis[_box]), (_axis[_box], _axis[_mid]))])
COUNTS = (len(_DISK), len(_EDGE), int(_DISK.sum()), int(_EDGE.sum()))
require(COUNTS == (4225, 7434, 797, 1594), "grid and edge populations")


def geometry(error):
    """Return full h, full d, central h, central d after the same full affine projection."""
    z = grid(error)
    a = z.reshape(-1, 4225)
    # An exactly represented datum cancels before applying the global QR projection.
    a = a-a[:, 2112:2113]
    p = a-(a@_Q)@_Q.T
    view = p.reshape(-1, 65, 65)
    edges = np.concatenate([(_D@view@_B.T).reshape(len(p), -1),
                            (_B@view@_D.T).reshape(len(p), -1)], axis=1)
    cols = [np.mean(t*t, axis=1) for t in (p, edges, p[:, _DISK], edges[:, _EDGE])]
    return np.stack(cols, axis=-1).reshape(*z.shape[:-2], 4)


# Independent overlap construction. Each row lists the 25 absolute indices in a window.
_i, _j = np.indices((61, 61))
_r, _s = np.indices((5, 5))
_INDEX = (65*_i+_j).reshape(-1, 1)+(65*_r+_s).ravel()
_cover = np.bincount(_INDEX.ravel(), minlength=4225)
_root = 1./np.sqrt(_cover[_INDEX].astype(float))
_X = np.column_stack((np.ones(25), _r.ravel()-2, _s.ravel()-2))
_LOCAL = np.linalg.qr(_root[..., None]*_X)[0]
require(np.max(np.abs(np.bincount(_INDEX.ravel(), (_root**2).ravel())-1)) < 2e-15, "overlap")


def details(images):
    """Stack all local weighted residuals. Subtract the local centre before whitening."""
    z = grid(images).reshape(-1, 4225)
    w = z[:, _INDEX]
    w = (w-w[:, :, 12:13])*_root
    rhs = w.transpose(1, 2, 0)
    v = rhs-_LOCAL@(_LOCAL.transpose(0, 2, 1)@rhs)
    flat = v.transpose(2, 0, 1).reshape(len(z), -1)/65
    # Use spread, not absolute datum, to classify roundoff-only affine residuals.
    flat[np.linalg.norm(flat, axis=1) <= 32*np.finfo(float).eps*np.ptp(z, axis=1)] = 0.
    return flat


def morphology(truth, predictions):
    """Columns A, B, C, amplitude bias squared, direct squared detail error."""
    t = grid(truth)
    require(t.ndim == 2, "one reference")
    both = np.concatenate((t[None], grid(predictions).reshape(-1, 65, 65)))
    v = details(both)
    u, images = v[0], v[1:]
    a = np.linalg.norm(u)
    direction = u/a if a else np.zeros_like(u)
    b = images@direction
    c = np.linalg.norm(images-b[:, None]*direction, axis=1)
    err = np.sum((images-u)**2, axis=1)
    bias = (a-b)**2
    require(np.isfinite(err).all() and np.allclose(err, bias+c*c, atol=1e-13, rtol=1e-12),
            "detail decomposition")
    return np.column_stack((np.full(len(b), a), b, c, bias, err))


def canonical(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def decode(raw):
    boundary = 8*4225*len(METHODS)
    arrays = np.frombuffer(raw[:boundary], "<f8").reshape(len(METHODS), 65, 65)
    obj = json.loads(raw[boundary:])
    require(canonical(obj) == raw[boundary:] and set(obj) == {"notes", "region"}, "payload")
    require(set(obj["notes"]) == set(METHODS[4:]), "updates")
    lo, hi = obj["region"]
    require(0 <= lo <= hi <= 1 and all(v*128 == int(v*128) for v in (lo, hi)), "interval")
    return grid(arrays), obj["notes"], (lo, hi)


def better(base, value):
    return all((x-y) > 1e-8 and (x-y) >= .01*x for x, y in zip(base, value, strict=True))


def flags(base, trial):
    """Require joint improvement on one actual scene before any counting across scenes."""
    good = better(base[:2], trial[:2])
    # columns: h d inner_h inner_d A B C p l
    damage = trial[7]-base[7] > 1e-8
    shrink = damage and 0 <= trial[5] < base[5] <= base[4]
    return dict(useful=int(good), central=int(good and better(base[2:4], trial[2:4])),
                shape=int(good and better(base[7:9], trial[7:9])),
                worse=int(any(y-x > 1e-10 for x, y in zip(base[:2], trial[:2]))),
                amp_worse=int(damage), strict=int(shrink), lossy=int(good and shrink))


def parse_update(name, note, region, trial, plane):
    w = note["weights"]
    lb = note["lb"]
    width = 5 if name in METHODS[4:7] else 7 if name == "no_phase" else 8
    require(len(w) == width and len(lb) == 2 and all(type(v) in (float, int) and isfinite(v)
            for v in w+lb) and min(w) >= 0 and sum(w) <= 1.+1e-12, "weight/lb domain")
    active = any(w)
    if active:
        require(min(lb) > 0, "nonpositive bound")
    else:
        require(not any(lb) and np.array_equal(plane, trial), "stop")
    if width == 8:
        interval = {"nominal": (0., 0.), "stress": (1., 1.), "segment": (0., 1.), "full": region}[name]
        require(note["noise"] == ("calibrated" if name == "full" else name)
                and tuple(note["interval"]) == interval and note["moved"] is active, "mode")
        require(note["names"] == ["low", "anti", "ring", "hybrid", "boost", "detail", "east_boost", "waves"],
                "directions")
        waves = note["waves"]
        require(waves == sorted(set(waves)) and all(type(i) is int and 0 <= i < 2048 for i in waves), "waves")
    else:
        require(set(note) == {"weights", "lb"}, "extra update fields")
        waves = []
    return int(active), lb, dict(method=name, waves="|".join(map(str, waves)),
                                 **{f"w{i}": v for i, v in enumerate(w+[""]*(8-width))})


def scene(idx, group, family, regime, y, truth, raw):
    """Return predicted-score rows, update metadata and unprotected excess diagnostics."""
    require(family in FAMILIES and regime in REGIMES, "scene identity")
    z, notes, region = decode(raw)
    require(z[0].tobytes() == grid(y).tobytes(), "different observation")
    scores = np.column_stack((geometry(z-truth), morphology(truth, z)))
    require(np.all(np.isfinite(scores)) and scores[0, 4] > 0 and
            np.all(scores[:, 8] <= scores[:, 0]+1e-10), "detail/global contract")
    base = scores[1]
    rows, weights, unprotected = [], [], []
    for j, (name, a) in enumerate(zip(METHODS, scores, strict=True)):
        gh, gd = base[:2]-a[:2]
        row = dict(case=idx, group=group, family=family, regime=regime, method=name,
                   **dict(zip(NUMERIC, map(float, (*a[:2], gh, gd, *a[2:])), strict=True)),
                   **flags(base, a), action="", gap="", lb_h="", lb_d="", lo=region[0], hi=region[1],
                   miss=int(not region[0] <= REGIMES.index(regime)/2 <= region[1]))
        if name in notes:
            act, (lh, ld), meta = parse_update(name, notes[name], region, z[j], z[1])
            weights.append(dict(case=idx, **meta))
            row.update(action=act, lb_h=lh, lb_d=ld)
            over = int(max(lh-gh, ld-gd) > 1e-10)
            if name in ("nominal", "stress") and name != regime:
                unprotected.append(dict(case=idx, regime=regime, method=name, excess=over,
                                        action=act, worse=row["worse"], useful=row["useful"]))
            else:
                row["gap"] = over
        rows.append(row)
    return rows, weights, unprotected
