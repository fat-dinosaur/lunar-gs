"""Image-only reconstruction for E007. No label, file or quality reader here."""
from pathlib import Path
import sys
import numpy as np

DIR = Path(__file__).resolve().parent
ALG = DIR.parent
DATA = ALG.parent / "04_月球数据"
sys.path[:0] = [str(ALG / "wide_stereo"), str(ALG)]
from dense import initial, refine_bundle  # noqa: E402
from directions import axes, evidence, ranking  # noqa: E402
from geometry import build, orbit  # noqa: E402


METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
UPDATES = METHODS[2:]
DOMAINS = ("plane_support", "steep_or_unstable_plane", "no_clean_winners", "singular_plane",
           "nonfinite_motion", "no_match", "empty crop")


def select(photometric, balanced):
    """Require an original competitor; pruning must never promote a rejection."""
    def accepted(r):
        return r["status"] == "ok" and len(r["refined"]) >= 2
    if not accepted(balanced):
        return ("no_competitor" if balanced["status"] == "ok" else balanced["status"]), None
    b = balanced["refined"][0]
    if accepted(photometric):
        p = photometric["refined"][0]
        if abs(p["height_m"]-b["height_m"]) > 40. or abs(p["bias_px"]-b["bias_px"]) > 4.:
            return "conflict", None
    return "ok", b


def wide(views, strips):
    layers = [st.filtered(1.8, 6.) for st in strips]
    hh, bb = axes(False)
    c = evidence(views, layers, hh, bb, 8., 11)
    result = {m: ranking(views, strips, c, hh, bb, m) for m in ("intensity", "balanced")}
    status, chosen = select(result["intensity"], result["balanced"])
    return dict(status=status, modes=result, chosen=chosen)


def methods(a):
    from relief_inverse import refine as inverse
    b = refine_bundle(a)
    for key, loss in (("inverse", "pair"), ("joint", "joint")):
        fit = inverse(a["images"], a["residual_init_m"], a["slopes"], gsd_m=2.,
                      steps=40, device="cpu", max_abs_m=60., max_update_m=2.5,
                      anchor=.00020, curvature=.00065, affine=True, photo=True,
                      method=loss, kernel="cubic", mismatch=False)
        b[key] = fit["residual_m"]+a["plane"]
        for name in ("valid", "usable", "coverage"):
            b[key+"_"+name] = fit[name]
    all_maps = {**a, **b}
    mask = np.isfinite(a["stereo"])
    for k in UPDATES:
        if not np.array_equal(mask, np.isfinite(b[k])):
            raise ValueError("a method filled a missing initial height")
        if (np.abs(b[k][mask]-a["stereo"][mask]) > 2.501).any():
            raise ValueError("height update outside trust region")
        if not np.array_equal(b["gs_valid"], b[k+"_valid"]):
            raise ValueError("initial support is not shared")
    all_maps["fixed"] = mask & b["gs_valid"]
    all_maps["common"] = np.logical_and.reduce([mask]+[b[k+"_usable"] for k in UPDATES])
    return all_maps


def solve_pair(cams, lon, lat, strips):
    """Use angular coordinates solely to define the grid and both cameras."""
    views = build(cams, lon, lat)
    result = wide(views, strips)
    if result["status"] != "ok":
        return result, {}
    choice = result["chosen"]
    try:
        a = initial(views, strips, choice["height_m"], choice["bias_px"])
    except ValueError as exc:
        if str(exc) not in DOMAINS:
            raise
        result["status"] = str(exc)
        return result, {}
    b = methods(a)
    result["counts"] = {k: int(b[k].sum()) for k in ("fixed", "common")}
    result["counts"]["stereo"] = int(np.isfinite(a["stereo"]).sum())
    result["counts"].update({k: int(b[k+"_usable"].sum()) for k in UPDATES})
    return result, b
