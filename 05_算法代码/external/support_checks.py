"""Physical 20/40/60m disk stress at fixed axes, plus a zero-elevation image proxy."""
from functools import lru_cache

import numpy as np
from model import METHODS
from footprints import footprint
from laser_support import eight_offsets, stencil
from geometry import build, orbit
from directions import evidence
from sweep import cropped

DIAMETERS = (20, 40, 60)
OFFSETS = np.vstack(([0., 0.], eight_offsets(10.), eight_offsets(50.)))


@lru_cache(maxsize=1)
def weights():
    rows = []
    for d in DIAMETERS:
        for east, south in OFFSETS:
            x, y = 48+east/2., 48+south/2.
            i, j = int(np.floor(x)), int(np.floor(y))
            r, c, w, err = stencil(d/4., x-i, y-j, False)
            if (not (np.all((0 <= r+j) & (r+j <= 96)) and
                     np.all((0 <= c+i) & (c+i <= 96))) or
                    err > 1e-8 or abs(w.sum()-1.) > 1e-10):
                raise ValueError("disk stencil")
            rows.append((r+j, c+i, w))
    return rows


def stress(surface, mask, primary):
    """guard40 guarantees >80 m clearance, also sufficient for every stress disk."""
    if not primary["guard40"]:
        return None
    if primary["clearance_m"] <= 80.:
        raise ValueError("missing 80 m common disk clearance")
    values = []
    for r, c, w in weights():
        if not mask[r, c].all() or not np.isfinite(surface[r, c]).all():
            raise ValueError("unsupported footprint")
        values.append(float(w @ surface[r, c]))
    x = np.array(values).reshape(len(DIAMETERS), len(OFFSETS))
    if not np.allclose(x[1, [0, *range(9, 17)]],
                       [primary["d40_m"], *primary["shifted40_m"]], atol=1.e-9, rtol=1.e-12):
        raise ValueError("changed offset order")
    return x.tolist()


def diagnostic_support(maps, lon, lat):
    """Offer per-surface availability counts only. Never change the common comparison."""
    if not maps:
        return {}
    out = {}
    for m in METHODS:
        mask = np.isfinite(maps[m])
        if m != "plane":
            mask &= maps[m+"_inside"]
        if m not in ("stereo", "plane"):
            mask &= maps[m+"_usable"]
        check = footprint(maps[m], mask, lon, lat)
        out[m] = {k: check[k] for k in ("n", "nominal40", "guard40", "clearance_m")}
    return out


def proxy(cams, imgs, lon, lat):
    """At the h=0 reference, not at a fitted terrain. Summary only, no screening."""
    signals = []
    for pid, st in zip(orbit.PIDS, imgs, strict=True):
        x, y = np.rint(cams[pid].project(orbit.world(lon, lat))).astype(int)
        u, v = x-st.left, y-st.top
        block = st.data[max(0,v-64):v+65, max(0,u-64):u+65]
        z = block[np.isfinite(block)].astype(np.float64)
        low, mid, high = (np.percentile(z,[10,50,90]) if len(z) else (None,)*3)
        signals.append(dict(n=int(z.size), p10=low, p50=mid, p90=high,
                            spread=high-low if len(z) else None))
    if any(s["n"] < 129**2*.95 for s in signals):
        name = "partial"
    elif min(s["p50"] for s in signals) < .02:
        name = "dim"
    elif min(s["spread"] for s in signals) < .01:
        name = "low_contrast"
    else:
        name = "other"
    return dict(category=name, views=signals)


def interpolated(cams, strips, lon, lat, result):
    """Diagnostic re-score only. It never enters acceptance or the reconstruction."""
    q = result["modes"]["balanced"]
    if not q["refined"]:
        return None
    leader = q["refined"][0]
    h, b = float(leader["height_m"]), float(leader["bias_px"])
    views = build(cams, lon, lat)
    layers = [s.filtered(.85, 4.) for s in cropped(views, strips, h, b)]
    scores = evidence(views, layers, np.array([h]), np.array([b]), 4., 12)[:, 0, 0]
    return dict(score=float(np.mean(scores)) if np.isfinite(scores).all() else None,
                discrete=leader["score"], maximum_challengers=5,
                challenger_slots_used=len(result.get("raw_challengers", [])),
                components=[float(x) if np.isfinite(x) else None for x in scores])
