"""R346. CPU-only R338 gate reuse for the two E065 left views. No per-site output."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Bag

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
WORKTREES = REV.parents[2]
ARMS = ("D", "PDSA")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def pinned(path, sha):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, path.name)
    return raw


def module(group, name, sha):
    path = REV/group/(name+".py")
    pinned(path, sha)
    old = sys.path[:]
    try:
        sys.path.insert(0, str(path.parent))
        m = importlib.import_module(name)
        require(Path(m.__file__).resolve() == path, "module collision")
        return m
    finally:
        sys.path[:] = old


g = module("R333", "geometry333", "447a95eb8c968db341c9a61250534de32b35359a0b6b331e1e3cbe7f2061265c")
r = module("R333", "score333", "6c8f97a6f2ee46c488d9a63aca072428966e45ae3d9134df8aa4ac08d38d414e")
src = module("R338", "source338", "2787e9b146d5647ca238487ce506d7c4bc58797b7911ebc1747be021d8217980")
p = module("R338", "photo338", "b932ad3c935b333f090dc483b602d452e99fe968fb9d20bd02fcce26101922ca")


def inputs(run, polar):
    pin = json.loads(pinned(REV.parent/"records/E065/predictions.json",
                            "d73a2510e11a3cc1a850ee62ed70a681a6e713e03fe222031f19b15821dcb4ae"))
    cfg, files = pin["config"], pin["files"]
    require(cfg["inputs"] == r.INPUT and cfg["camera"] ==
            dict(base=g.B, fx=g.F, fy=g.F, cx=src.CX, cy=src.CY, width=1281, height=385), "camera")
    require(files["D/init_view.npz"] == files["PDSA/init_view.npz"], "different starts")
    pair = r.fields(polar/"run/inputs/A_30.npz", r.INPUT,
                    ("left", "right", "valid_left", "valid_right", "K", "baseline_m"))
    # The R333 printed local CY rounds by one ULP. Use the stored full-frame K itself.
    require(cfg["camera"]["cy"] == pair["K"][1, 2]-g.Y0 == g.K_FULL[1, 2]-g.Y0 and
            cfg["camera"]["cx"] == pair["K"][0, 2]-g.X0 == g.K_FULL[0, 2]-g.X0, "local K")
    prior = r.fields(polar/"run/predictions/A_30.npz", r.START, ("disparity_px",))
    ref = r.fields(polar/"eval/A.npz", r.REFERENCE, ("q", "depth_m", "disparity_px"))
    scene = r.assemble(pair, prior, ref, r.terrain())
    # R333 uses sqrt for its own losses. R338's primary channel starts from raw DN.
    scene.left = pair["left"][g.CROP].astype(float)
    scene.right = pair["right"][g.CROP].astype(float)
    del pair, prior, ref
    views = {"sgbm": Bag(z=scene.start, d=scene.original, ok=scene.s)}
    for arm in ARMS:
        for stage in ("init", "final"):
            key = f"{arm}/{stage}_view.npz"
            vals = r.fields(run/key, files[key], ("z", "alpha"))
            z, a = (vals[k].astype(float) for k in ("z", "alpha"))
            require(z.shape == a.shape == g.SHAPE, "view shape")
            d, legal = g.validity(z, a)
            name = arm if stage == "final" else "init"
            if name in views:
                for k in ("z", "alpha"):
                    require(np.array_equal(vars(views[name])[k], vals[k], equal_nan=True), "init")
            views[name] = Bag(z=z, d=d, ok=legal["positive"], alpha=a)
    return scene, views


def direct(s, v, y, x):
    """Cross-check with sliding windows, two weights and ordinary inner products."""
    h, w = s.left.shape
    def windows(a):
        return np.lib.stride_tricks.sliding_window_view(a, (7, 7))
    l, r, lm, rm = map(windows, (s.left, s.right, s.vl, s.vr))
    result = np.full(len(y), np.nan)
    u = x-v.d[y, x]
    use = np.flatnonzero(v.ok[y, x] & (x >= 3) & (x < w-3) & (y >= 3) & (y < h-3)
                         & (u >= 3) & (u <= w-4))
    for i in range(0, len(use), 512):
        k = use[i:i+512]
        row, col = y[k]-3, x[k]-3
        low = u[k].astype(int)
        frac = (u[k]-low)[:, None, None]
        a, b = low-3, low-3+(u[k] > low)
        valid = np.all(lm[row, col] & rm[row, a] & rm[row, b], axis=(1, 2))
        L = l[row, col]
        R = (1-frac)*r[row, a] + frac*r[row, b]
        valid &= np.ptp(L, axis=(1, 2)) > 0
        valid &= np.ptp(R, axis=(1, 2)) > 0
        for j in np.flatnonzero(valid):
            q = L[j].ravel()-L[j].mean()
            t = R[j].ravel()-R[j].mean()
            result[k[j]] = (q @ t)/(np.linalg.norm(q)*np.linalg.norm(t))
    return result


def gates(run=None, polar=None, *, check=False):
    """Row-major crop (y,x) for all original coarse addresses. Return booleans in memory."""
    run = Path(run) if run is not None else WORKTREES/"dec29-lab/local/e65/run"
    polar = Path(polar) if polar is not None else WORKTREES/"dec29-polar/local/polar"
    s, views = inputs(run, polar)
    main = s.domains(s.windows["pooled"])["main"]
    y, x = np.nonzero(main & s.coarse)
    score, alt, front, back = {}, {}, {}, {}
    delta = {}
    for key, v in views.items():
        score[key] = p.zncc(s, v, y, x)[0]
        back[key] = v.ok[y, x] & (np.abs(v.z[y, x]-s.z[y, x]) <= 1.)
        front[key] = src.visibility(v)[y, x] == 4
        if check:
            alt[key] = direct(s, v, y, x)
            require(np.allclose(score[key], alt[key], rtol=0, atol=1e-10, equal_nan=True), "ZNCC")
            delta[key] = float(np.nanmax(np.abs(score[key]-alt[key])))
            require(np.array_equal(front[key], g.project_support(v.z, v.d, v.ok)[0][y, x] == 4),
                    "support")
    require(not back["sgbm"].any(), "original coarse")
    passed, ok, down, win = {}, {}, {}, {}
    for arm, other in (ARMS, ARMS[::-1]):
        for base in ("sgbm", "init", other):
            k = arm, base
            test = p.compare(score[arm], score[base])
            passed[k], ok[k], down[k] = test.passed, test.ok, test.down
            win[k] = front[arm] & front[base]
            if check:
                f, b = alt[arm], alt[base]
                legal = np.isfinite(f) & np.isfinite(b)
                require(np.array_equal(ok[k], legal) and
                        np.array_equal(passed[k], legal & (f >= .7) & (f-b > .15)) and
                        np.array_equal(down[k], legal & (f <= b)), "gate mismatch")
    return Bag(y=y, x=x, back=back, passed=passed, ok=ok, down=down, both_front=win,
               max_abs_zncc_diff=delta)


def counts(t):
    for arm, other in (ARMS, ARMS[::-1]):
        c, b, z = (t.back[a] for a in (arm, "init", other))
        masks = dict(rescued=c, new=c & ~b, only=c & ~z, common=c & z, kept=c & b,
                     lost=~c & b, unrescued=~c)
        n = {k: int(v.sum()) for k, v in masks.items()}
        require(n["rescued"] == n["new"]+n["kept"] == n["only"]+n["common"] ==
                len(t.y)-n["unrescued"] and n["kept"]+n["lost"] == int(b.sum()), "partition")
        for group, take in masks.items():
            def num(mask):
                return int((take & mask).sum())
            joint_pass = np.ones_like(c)
            joint_ok = joint_pass.copy()
            row = dict(arm=arm, subset=group, n=n[group])
            for key, a in (("sgbm", "sgbm"), ("init", "init"), ("other", other)):
                k = arm, a
                joint_pass &= t.passed[k]
                joint_ok &= t.ok[k]
                for tag, flag in (("ok", t.ok[k]), ("invalid", ~t.ok[k]),
                                  ("pass", t.passed[k]), ("no_gain", t.down[k]),
                                  ("pass_front", t.passed[k] & t.both_front[k])):
                    row[f"{key}_{tag}"] = num(flag)
                if key == "init":
                    row.update(two_ok=num(joint_ok), two_pass=num(joint_pass))
            row.update(three_ok=num(joint_ok), three_pass=num(joint_pass))
            yield row


def test():
    """Small artificial integer/fractional shifts, missing taps and strict thresholds."""
    rng = np.random.default_rng(346)
    R = rng.integers(1, 4095, (9, 22)).astype(float)
    L = R.copy()
    L[:, 4:] = (R[:, :-4]+R[:, 1:-3])/2
    valid = np.ones_like(R, bool)
    s = Bag(left=L, right=R, vl=valid, vr=valid.copy())
    v = Bag(d=np.full_like(R, 3.5), ok=valid)
    y, x = np.array([4, 4, 1]), np.array([7, 15, 10])

    def read():
        score = p.zncc(s, v, y, x)[0]
        np.testing.assert_allclose(score, direct(s, v, y, x), rtol=0, atol=1e-12, equal_nan=True)
        return score
    np.testing.assert_allclose(read(), [1., 1., np.nan], atol=1e-12, equal_nan=True)
    v.d.fill(-3.5)
    require(read()[0] < .7, "sign")
    v.d.fill(3.)
    s.vr[:, 0] = False
    require(np.isfinite(read()[0]), "zero-weight tap")
    v.d.fill(3.5)
    require(np.isnan(read()[0]), "invalid tap")
    s.right.fill(42.)
    require(np.isnan(read()).all(), "constant")
    gate = p.compare(np.array([.7, .7, .699, np.nan]), np.array([.55, .54, .3, .2]))
    np.testing.assert_array_equal(gate.passed, [False, True, False, False])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--score", action="store_true")
    cli.add_argument("--run", type=Path)
    cli.add_argument("--polar", type=Path)
    args = cli.parse_args()
    test()
    print("Synthetic checks passed")
    if args.score:
        checks = gates(args.run, args.polar, check=True)
        rows = list(counts(checks))
        print("N", len(checks.y), "max abs direct errors", checks.max_abs_zncc_diff)
        with (HERE/"counts.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
