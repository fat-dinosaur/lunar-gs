"""Post-hoc whole-family exclusions and sensitivity on all archived repairs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field343 import ARMS, HERE, domain, identity, model, view, g
from audit343 import n, stats

MODES = ("tiled", "no_tiles", "no_tiles_no_stop")
CUTS = ("keep_near", "keep_similar", "keep_near_similar", "remove_both",
        "keep_correct", "remove_correct")


def blend(a, z, stop):
    # For each slot, compute the transmittance independently of the primary routine.
    t = np.exp(np.cumsum(np.log1p(-a), axis=1))
    w = a*np.column_stack([np.ones(len(a)), t[:, :-1]])
    if stop:
        w[t < .0001] = 0.
    alpha = w.sum(1)
    p = np.divide(w, alpha[:, None], out=np.zeros_like(w), where=alpha[:, None] > 0)
    return alpha, np.where(alpha > 0., p @ z, np.nan), p


def stress(first, f, ids, d, v):
    select = d["coarse"] & v["good"]
    target = d["uv"][select]
    source, truth = d["source"][select], d["truth"][select]
    roots = first["xyz"].astype(float)
    origin = np.rint(g.F*roots[:, :2]/roots[:, 2:]+[g.CX, g.CY]).astype(int)
    # Only original main-domain addresses can receive labels at birth.
    where = np.full(g.SHAPE, -1, dtype=np.int64)
    where[d["uv"][:, 1], d["uv"][:, 0]] = np.arange(len(d["uv"]))
    k = where[origin[:, 1], origin[:, 0]]
    known = k >= 0
    same_d = abs(g.FB/roots[:, 2]-g.FB/d["source"][k]) <= .001
    assert (same_d | ~known).all()
    f0 = known & d["fine"][k]
    b0 = known & d["coarse"][k]
    assert np.array_equal(known & (abs(roots[:, 2]-d["truth"][k]) > 1.), b0)
    # Independent pose convention and quadratic form from the initial checks.
    x, y, z = f["xyz"].astype(float).T
    proj = g.F*np.column_stack([x/z, y/z])+[g.CX, g.CY]
    u = Rotation.from_quat(f["quat"][:, [1, 2, 3, 0]].astype(float)).as_matrix()
    a3 = u*f["scale"][:, None, :].astype(float)
    a2 = g.F/z[:, None, None]*(a3[:, :2]-(np.column_stack([x/z, y/z])[:, :, None]*a3[:, 2:]))
    c = a2 @ a2.transpose(0, 2, 1)+.3*np.eye(2)
    inv = np.linalg.inv(c)
    # q <= 2 log(255) because opacity <= 1. Cauchy gives necessary coordinate bounds.
    reach = np.sqrt(np.diagonal(c, axis1=1, axis2=2)*2*np.log(255.))+1e-9
    eig = np.linalg.eigvalsh(c)
    r = np.ceil(3*np.sqrt(eig.mean(1)+np.maximum(.1**.5, .5*(eig[:, 1]-eig[:, 0]))))
    by_z = np.argsort(z, kind="stable")
    tile = target//16
    pairs, group = np.unique(tile, axis=0, return_inverse=True)
    out = {mode: {} for mode in MODES}
    families = np.zeros(len(roots))

    for ncell, cell in enumerate(pairs):
        take = np.flatnonzero(group == ncell)
        pts = target[take]
        low, high = cell*16, cell*16+15
        pool = ((proj+reach >= low) & (proj-reach <= high)).all(1)
        j = by_z[pool[by_z]]
        assert j.size
        delta = pts[:, None, :]-proj[j]
        q = np.einsum("mki,kij,mkj->mk", delta, inv[j], delta)
        alpha = np.minimum(.99, np.exp(-.5*q)*f["alpha"][j])
        alpha[alpha < 1./255] = 0.
        # Equivalent to the two half-open integer bounds for nonnegative tile indices.
        tiled = ((proj[j]-r[j, None] < high+1) & (proj[j]+r[j, None] >= low+1)).all(1)
        b = ids[j]
        dist = np.linalg.norm(pts[:, None, :]-origin[b], axis=2)
        far = dist > 4
        away = abs(roots[b, 2]-source[take, None]) > 1.
        before = abs(roots[b, 2]-truth[take, None]) <= 1.
        after = abs(z[j]-truth[take, None]) <= 1.
        for mode, rows in out.items():
            aa = alpha*tiled if mode == "tiled" else alpha
            stop = mode != "no_tiles_no_stop"
            A, Z, p = blend(aa, z[j], stop)
            assert (A > 0.).all()
            def put(key, values):
                if key not in rows:
                    rows[key] = np.empty(len(target))
                rows[key][take] = values
            put("alpha", A)
            put("z", Z)
            for key, mask in dict(far=far, away=away, both=far & away, stayed=before & after,
                                  unknown=~known[b], orig_fine=f0[b], orig_coarse=b0[b],
                                  orig_middle=known[b] & ~f0[b] & ~b0[b],
                                  still_far=np.linalg.norm(delta, axis=2) > 4,
                                  closer_birth=roots[b, 2] < source[take, None]-1.,
                                  closer_final=z[j] < source[take, None]-1.,
                                  far_stayed=(far & before & after)).items():
                put(key, (p*mask).sum(1))
            put("move_px", p @ np.linalg.norm(proj[j]-origin[b], axis=1))
            put("offset_px", (p*np.linalg.norm(delta, axis=2)).sum(1))
            put("sd", np.sqrt((p*(z[j]-Z[:, None])**2).sum(1)))
            if mode == "tiled":
                np.add.at(families, b, p.sum(0))
            for cut, keep in zip(CUTS, (~far, ~away, ~(far | away), ~(far & away),
                                        before, ~before), strict=True):
                _, zz, _ = blend(aa*keep, z[j], stop)
                put(cut, zz)

    results = {}
    for mode, rows in out.items():
        assert np.allclose(sum(rows[key] for key in ("unknown", "orig_fine", "orig_coarse",
                                                     "orig_middle")), 1., rtol=0., atol=1e-12)
        row = results[mode] = dict(n=len(target), repaired=n(abs(rows["z"]-truth) <= 1.),
                                 delta_z_m=stats(abs(rows["z"]-v["z"][select]), True),
                                 delta_alpha=stats(abs(rows["alpha"]-v["alpha"][select]), True))
        row["original_farther"] = n(source > truth)
        row["source_z_m"] = stats(source)
        row["ref_z_m"] = stats(truth)
        row["min_source_minus_truth_m"] = float(np.min(source-truth))
        row["majority_stayed"] = n(rows["stayed"] > .5)
        row["majority_far_stayed"] = n(rows["far_stayed"] > .5)
        for key, values in rows.items():
            if key in CUTS:
                hit = np.isfinite(values)
                row[key] = dict(missing=n(~hit), bad=n(hit & (abs(values-truth) > 1.)),
                                repaired=n(hit & (abs(values-truth) <= 1.)))
            elif key not in ("alpha", "z"):
                row[key] = stats(values, True)
    assert np.isclose(families.sum(), len(target))
    shares = np.sort(families)[::-1]/len(target)
    results["root_concentration"] = dict(nonzero=n(shares > 0.), max_share=float(shares[0]),
                                         roots_to_half=int(np.searchsorted(shares.cumsum(), .5)+1),
                                         inverse_simpson=float(1/(shares @ shares)))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    for k in ("folder", "polar", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    o = p.parse_args()
    record = HERE.parents[1]/"records/E062/predictions.json"
    h = identity(o.folder, record)
    d = domain(o.polar)
    results = {}
    primary = json.loads((HERE/"report.json").read_bytes())
    for a in ARMS:
        v = view(o.folder, a, "final", h, d)
        results[a] = stress(*model(o.folder, a, h), d, v)
        check = primary["arms"][a]["bands"]["pooled"]["repair"]
        for k in ("sd", "far", "away", "both"):
            assert abs(results[a]["tiled"][k]["median"]-check[k]["median"]) < 1e-9
        for mode in MODES[1:]:
            results[a][mode]["same_counts"] = all(results[a][mode][k] == results[a]["tiled"][k] for k in CUTS)
        print(a, results[a]["tiled"]["n"])
    assert identity(o.folder, record) == h
    with o.output.open("x", encoding="utf8", newline="\n") as fp:
        fp.write(json.dumps(results, sort_keys=True, indent=2, allow_nan=False)+"\n")
