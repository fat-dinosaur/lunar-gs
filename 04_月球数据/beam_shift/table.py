"""R018 weights, common-shift witnesses and signed MAE bounds."""
from collections import defaultdict

import numpy as np

from .branch import mesh, solve


def _keys(values, size):
    if len(values) != size:
        raise ValueError("key length mismatch")
    result = []
    for key in values:
        if isinstance(key, np.generic):
            key = key.item()
        if not isinstance(key, (str, int)) or isinstance(key, bool) or key == "":
            raise ValueError("identifiers must be nonempty strings or integers")
        result.append(key)
    return result


def hierarchical_weights(track, center, frame, direction_bin):
    """Equal shares for each populated child, then equal split among leaf edges."""
    size = len(track)
    if size == 0:
        raise ValueError("empty comparison")
    levels = [_keys(a, size) for a in (track, center, frame, direction_bin)]
    parent = [()]*size
    w = np.ones(size)
    for keys in levels:
        children = defaultdict(set)
        for p, k in zip(parent, keys):
            children[p].add(k)
        w /= [len(children[p]) for p in parent]
        parent = [p+(k,) for p, k in zip(parent, keys)]
    count = defaultdict(int)
    for p in parent:
        count[p] += 1
    return w/[count[p] for p in parent]


def _gap(outer, witness):
    return np.maximum(0., (witness-outer)*np.array([1., -1.]))


class ShiftTable:
    """Continuous P1 offset table. Axis order is [edge, method, south, east]."""

    def __init__(self, axis_m, pred_m, reference_m, weights, track, frame, *,
                 radius_m=None, valid=None, error_m=0.):
        axis = np.array(axis_m, float, copy=True)
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                or not (np.diff(axis) > 0).all() or not axis[0] < 0. < axis[-1]):
            raise ValueError("one increasing axis bracketing zero required")
        if radius_m is not None and not 0. <= radius_m <= min(-axis[0], axis[-1]):
            raise ValueError("disk must fit inside the translation table")
        p = np.ma.asarray(pred_m, dtype=float).filled(np.nan)
        if p.ndim != 4 or p.shape[2:] != (len(axis),)*2 or p.shape[0] < 1 or p.shape[1] < 2:
            raise ValueError("pred_m must be [edges,methods,south,east]")
        e, m = p.shape[:2]
        ref = np.ma.asarray(reference_m, dtype=float).filled(np.nan)
        w = np.ma.asarray(weights, dtype=float).filled(np.nan)
        if (ref.shape != (e,) or w.shape != (e,) or not np.isfinite(w).all()
                or (w <= 0.).any() or abs(w.sum()-1.) > 1.e-10):
            raise ValueError("one reference and positive frozen weights summing to one required")
        ok = np.ones((e, m), bool) if valid is None else np.ma.filled(valid, False)
        if ok.shape != (e, m) or ok.dtype.kind != "b":
            raise ValueError("valid must be a boolean [edges,methods] matrix")
        err = np.ma.asarray(error_m, dtype=float).filled(np.nan)
        if err.ndim == 0:
            err = np.full((e, m), err.item())
        if err.shape != (e, m) or (err < 0.).any():
            raise ValueError("error_m must be nonnegative scalar or [edges,methods]")
        self.track = _keys(track, e)
        self.frame = _keys(frame, e)
        self.axis, self.radius, self.w = axis, radius_m, w.copy()
        self.error = err.copy()
        self.full = ok & np.isfinite(p).all(axis=(2, 3)) & np.isfinite(ref[:, None]) & np.isfinite(err)
        self.residual = (p-ref[:, None, None, None]).reshape(e, m, -1).transpose(2, 0, 1)
        self.triangles, self.ids = mesh(axis)
        self.e, self.m = e, m
        for a in (self.axis, self.w, self.error, self.full, self.residual):
            a.flags.writeable = False

    def _groups(self, mode):
        groups = defaultdict(list)
        if mode not in ("track", "frame", "edge"):
            raise ValueError("mode must be track, frame or edge")
        for i, (track, frame) in enumerate(zip(self.track, self.frame)):
            key = (track,) if mode == "track" else (track, frame) if mode == "frame" else (i,)
            groups[key].append(i)
        return [(key, np.array(rows, int)) for key, rows in groups.items()]

    def _values(self, shifts):
        a = self.axis
        x = np.asarray(shifts, float)
        if (x.shape != (self.e, 2) or not np.isfinite(x).all()
                or (x < a[0]).any() or (x > a[-1]).any()):
            raise ValueError("expected in-domain [edge,2] displacements")
        if self.radius is not None and (np.hypot(*x.T) > self.radius+1.e-12*(1.+self.radius)).any():
            raise ValueError("witness outside disk")
        cell = np.minimum(np.searchsorted(a, x, side="right")-1, len(a)-2)
        u, v = ((x-a[cell])/(a[cell+1]-a[cell])).T
        idx = cell[:, 1]*len(a)+cell[:, 0]
        edge = np.arange(self.e)
        z = self.residual
        return (z[idx, edge]*(1.-np.maximum(u, v))[:, None]
                +z[idx+1, edge]*np.maximum(u-v, 0.)[:, None]
                +z[idx+len(a), edge]*np.maximum(v-u, 0.)[:, None]
                +z[idx+len(a)+1, edge]*np.minimum(u, v)[:, None])

    def mae(self, shifts_es_m, mode="track"):
        """Evaluate all methods at exactly the same feasible set of group shifts."""
        x = np.asarray(shifts_es_m, float)
        r = self._values(x)
        for _, rows in self._groups(mode):
            if not (x[rows] == x[rows[0]]).all():
                raise ValueError("different displacements in a shared group")
        return np.where(self.full.all(axis=0), self.w@abs(r), np.nan)

    def compare(self, baseline=0, candidate=1, *, mode="track", tolerance_m=1.e-4,
                max_splits=512, replay=None):
        """Bound baseline MAE minus candidate MAE. Budget per independent group."""
        methods = np.asarray([baseline, candidate])
        if (methods.dtype.kind not in "iu" or (methods < 0).any() or (methods >= self.m).any()
                or baseline == candidate):
            raise ValueError("different valid method indices required")
        if (not np.isfinite(tolerance_m) or tolerance_m < 0.
                or not isinstance(max_splits, (int, np.integer)) or max_splits < 0):
            raise ValueError("invalid tolerance or split budget")
        groups = self._groups(mode)
        covered = self.full[:, methods].all(axis=1)
        out = dict(ok=bool(covered.all()), baseline=int(baseline), candidate=int(candidate), mode=mode,
                   tolerance_m=float(tolerance_m), max_splits=int(max_splits),
                   coverage=float(self.w[covered].sum()), missing_edges=np.flatnonzero(~covered).tolist())
        if not out["ok"]:
            # Keep original mass. Unknown nonnegative losses have no finite
            # upper cap. Known absolute P1 losses are bounded by node maxima.
            limits = []
            for method in methods:
                available = self.full[:, method]
                lim = np.full(self.e, np.inf)
                lim[available] = abs(self.residual[:, available, method]).max(axis=0)
                limits.append(lim)
            out.update(outer_m=np.array([-self.w@limits[1], self.w@limits[0]]),
                       source_outer_m=np.array([-self.w@(limits[1]+self.error[:, candidate]),
                                                self.w@(limits[0]+self.error[:, baseline])]),
                       reason="incomplete", converged=False)
            return out
        if replay is not None and len(replay) != len(groups):
            raise ValueError("group count mismatch")
        shifts = np.empty((2, self.e, 2))
        outer = np.zeros(2)
        details = []
        for k, (key, rows) in enumerate(groups):
            mass = float(self.w[rows].sum())
            r = self.residual[:, rows[:, None], methods]
            result = solve(self.triangles, self.ids, r, self.w[rows]/mass, self.radius,
                           tolerance_m, max_splits, None if replay is None else replay[k])
            outer += result["outer_m"]*mass
            shifts[:, rows] = result["shifts_es_m"][:, None, :]
            details.append(dict(key=key, mass=mass, **result))
        # Independent replay of both witnesses on the original, unsplit table.
        scores = np.stack([self.mae(x, mode) for x in shifts])
        witness = scores[:, baseline]-scores[:, candidate]
        if (not np.isfinite(witness).all() or witness[0] > witness[1]+1.e-9
                or (witness < outer[0]-1.e-9).any() or (witness > outer[1]+1.e-9).any()):
            raise ArithmeticError("invalid joint witness")
        gap = _gap(outer, witness)
        err = float(self.w@self.error[:, methods].sum(axis=1))
        padding = np.array([-err, err])
        source = outer+padding
        inner = witness-padding
        out.update(outer_m=outer, witness_m=witness, gap_m=gap, shifts_es_m=shifts, mae_m=scores,
                   converged=bool(gap.max() <= tolerance_m), groups=details,
                   source_error_m=err, source_outer_m=source, source_inner_endpoints_m=inner,
                   source_gap_m=gap+2.*err, splits=sum(d["splits"] for d in details))
        return out

    def compare_all(self, baseline=0, **options):
        return {j: self.compare(baseline, j, **options) for j in range(self.m) if j != baseline}

    def audit(self, out):
        """Replay the entire partition without priority choices and check all witnesses."""
        args = {k: out[k] for k in ("baseline", "candidate", "mode", "tolerance_m", "max_splits")}
        rebuilt = self.compare(**args, replay=[g["trace"] for g in out["groups"]])
        for key in ("ok", "splits", "converged", "missing_edges"):
            if out[key] != rebuilt[key]:
                raise ValueError("audit mismatch in "+key)
        for key in ("outer_m", "witness_m", "shifts_es_m", "mae_m", "gap_m", "coverage",
                    "source_outer_m", "source_inner_endpoints_m", "source_gap_m", "source_error_m"):
            np.testing.assert_allclose(out[key], rebuilt[key], rtol=0., atol=1.e-11, equal_nan=True)
        for g, other in zip(out["groups"], rebuilt["groups"]):
            if tuple(g["key"]) != other["key"]:
                raise ValueError("group identifier mismatch")
            for key in ("stop", "splits", "leaves"):
                if g[key] != other[key]:
                    raise ValueError("group mismatch in "+key)
            for key in ("mass", "outer_m", "shifts_es_m"):
                np.testing.assert_allclose(g[key], other[key], rtol=0., atol=1.e-11)
        return True
