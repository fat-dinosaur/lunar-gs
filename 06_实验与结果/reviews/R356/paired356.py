"""Post hoc: surviving hard IDs and the same original addresses."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit356 as a


def check(run, seeds, polar):
    h, seed = a.verify(run, seeds)
    views, xyz, strong, _ = a.read(run, seeds, h, seed)
    xy, _, _ = a.project(xyz[strong])
    base = np.arange(len(xy))
    snapshots = {}
    for step in a.STAGES:
        name = f"hard/adaptive/{step}.npz"
        snap = a.r.fields(run/name, h[name], ("xyz", "id", "parent", "born"))
        ids, pts = snap["id"], snap["xyz"].astype(float)
        assert len(np.unique(ids)) == len(ids) and ids.dtype.kind in "iu" and (ids >= 0).all()
        assert np.isfinite(pts).all() and (pts[:, 2] > 0).all()
        keep = ids < len(base)
        assert np.array_equal(keep, (snap["born"] == 0) & (snap["parent"] == -1))
        matter = np.full((len(base), 3), np.nan)
        matter[ids[keep]] = pts[keep]
        snapshots[step] = matter
    initial = snapshots["init"]
    assert np.array_equal(a.project(initial)[0], xy)
    domains, _, _ = a.reference(polar)
    assert np.all(~np.isfinite(snapshots["final"][:, 2]) | np.isfinite(snapshots["mid"][:, 2]))
    x, y = xy.T
    out = {}
    for domain, mask in domains.items():
        take = mask[y, x]
        assert a.n(take) == (248 if domain == "main" else 195)
        for step in ("mid", "final"):
            curr = snapshots[step]
            sel = take & np.isfinite(curr[:, 2])
            ij = y[sel], x[sel]
            old, new = views["hard_init"], views["hard_"+step]
            assert (old[1][ij] & new[1][ij]).all()
            dz = curr[sel, 2]-initial[sel, 2]
            render = new[0][ij]-old[0][ij]
            def uv(t):
                return a.g.F*t[sel, :2]/t[sel, 2:]
            dist = np.linalg.norm(uv(curr)-uv(initial), axis=1)
            def shifts(d):
                return dict(signed_mm=float(1000*d.mean()), abs_mm=float(1000*abs(d).mean()))
            out[domain+"_"+step] = dict(n=a.n(take), kept=a.n(sel), missing=a.n(take & ~sel),
                center=shifts(dz), fixed_pixel=shifts(render), median_px=float(np.median(dist)))
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    for key in ("run", "seeds", "polar", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    opt = p.parse_args()
    result = check(opt.run, opt.seeds, opt.polar)
    with opt.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
