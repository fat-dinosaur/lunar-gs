"""R243. CPU-only local sensitivity audit, E047 synthetic development inputs."""
import os

for var in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "BLIS"):
    os.environ[var + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENE = ROOT / "05_算法代码/stereo_gs"
TABLE = HERE.parents[1] / "records/E047"
sys.path.insert(0, str(SCENE))
import scene41 as sc

SEEDS = range(47001, 47013)
AMPS = (0., 1.2)
RADII = (0, 1, 3, 5)
SIGMA, TAU, TOL = .003, .016352, 1.e-10
X0, Y0 = 79.5, 47.5
H, W = sc.K.height, sc.K.width
FB = sc.K.fx * sc.K.base
f = np.arange(3) / 3 - 1/3
U, V = np.meshgrid(*[(np.arange(n)[:, None]+f).ravel() for n in (W, H)])
GRID = sc.masks()["grid"]
X, Y = [v[GRID] for v in sc.K.grid()]
MASKS = dict(grid=np.ones(X.shape, bool), inside=sc.r2(X, Y) <= 1)
assert [m.sum() for m in MASKS.values()] == [6400, 812] and FB == 960.
assert sc.train_targets().sum() == 2*86**2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline():
    manifest = json.loads((TABLE/"manifest.json").read_text("utf8"))
    checks = {}
    for name in ("scene41.py", "trial47.py", "trial43.py"):
        p = SCENE/name
        checks[name] = digest(p)
        assert checks[name] == manifest["inputs"][p.relative_to(ROOT).as_posix()]
    p = TABLE/"trials.csv"
    checks[p.name] = digest(p)
    assert checks[p.name] == manifest["outputs"][p.name]
    cases = manifest["run"]["cases"]
    assert [i for i, (a, b) in enumerate(cases) if a == b] == [1, 4]
    cols = ("seed", "amp", "grid", "inside")
    rows = []
    with p.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            i = int(row["case"])
            if row["mode"] == "T" and i in (1, 4):
                values = [1000*float(row["mae_"+m]) for m in MASKS]
                rows.append(dict(zip(cols, [int(row["seed"]), cases[i][0], *values])))
    assert sorted((r["seed"], r["amp"]) for r in rows) == [(s, a) for s in SEEDS for a in AMPS]
    assert round(np.mean([r["grid"] for r in rows]), 2) == 30.66
    return rows, checks


def formed(raw):
    # No mixing along the feature dimension. Match the two native spatial filters.
    avg = raw.reshape(H, 3, W, 3).mean((1, 3))
    return gaussian_filter(avg, .45)


def image_columns(seed, amp, right):
    """Return noise-free image, t/slope, exposure, shared shift, 16 phases."""
    u = sc.on_left(U, V, amp) if right else U
    r = sc.radiance(seed, u, V)
    g = np.random.default_rng(seed)
    theta, phi = g.uniform(0., 2*np.pi, (2, 16))
    freq = 2*np.pi / g.uniform(3.5, 15., 16)
    chain = .09*(1-((r-.45)/.36)**2)
    phases = []
    dx = np.zeros_like(u)
    for t, p, w in zip(theta, phi, freq):
        deriv = -chain * np.sin((np.cos(t)*u+np.sin(t)*V)*w+p)
        phases.append(formed(deriv))
        dx += (np.cos(t)*w) * deriv

    mu = formed(r)
    if right:
        z = sc.surface(u, V, amp)
        dz = -4*amp*(u-X0)/256 * np.maximum(1-sc.r2(u, V), 0.)
        scale = 1+FB*dz/z**2
        assert np.min(scale) > .8
        j = dx / scale
        geom = [formed(j*q) for q in (1., u-X0, V-Y0)]
        exp = [mu, np.ones_like(mu)]
    else:
        geom = [np.zeros_like(mu)]*3
        exp = [np.zeros_like(mu)]*2
    columns = np.stack([*geom, *exp, formed(dx), *phases], axis=-1)
    return mu, columns


def noise_check(seed, amp, mu):
    rng = np.random.default_rng([seed, 411])
    epsilon = rng.normal(0, SIGMA, mu.shape)
    images = np.clip(mu + epsilon, 0, 1).astype(np.float32)
    np.testing.assert_array_equal(images, sc.stereo(seed, amp))
    np.testing.assert_array_equal(mu.astype(np.float32), sc.stereo(seed, amp, noise=0))
    return epsilon


def derivative_check(seed, amp, jac):
    """Independent finite shifts, joint slope, shared motion and phase vector."""
    q = np.arange(1, 17)/16
    q[::2] *= -1
    errors = {}
    for mode, col in (("t", jac[1, :, :, 0]), ("x", jac[1, :, :, 1]),
                      ("y", jac[1, :, :, 2]), ("shift", jac[..., 5]),
                      ("phases", jac[..., 6:]@q)):
        h = 1e-6 if mode in ("x", "y") else 1e-5
        sides = []
        for sign in (-1, 1):
            t = h*sign
            if mode in ("t", "x", "y"):
                u = U+32.
                for _ in range(22):
                    du = {"t": 1., "x": u-X0, "y": V-Y0}[mode]
                    u = U + FB/sc.surface(u, V, amp) + t*du
                value = formed(sc.radiance(seed, u, V))
            else:
                pair = (U, sc.on_left(U, V, amp))
                if mode == "shift":
                    value = np.stack([formed(sc.radiance(seed, u+t, V)) for u in pair])
                else:
                    rng = np.random.default_rng(seed)
                    theta, phi = rng.uniform(0, 2*np.pi, (2, 16))
                    freq = 2*np.pi / rng.uniform(3.5, 15., 16)
                    def image(u):
                        c = sum(np.cos((np.cos(a)*u + np.sin(a)*V)*w+b)
                                for a, b, w in zip(theta, phi+t*q, freq))
                        return formed(.45+.36*np.tanh(c/4))
                    value = np.stack([image(u) for u in pair])
            sides.append(value)
        approx = (sides[1]-sides[0])/(2*h)
        errors[mode] = float(np.linalg.norm(col-approx)/np.linalg.norm(col))
    assert max(errors.values()) <= 1e-5, errors
    return errors


def alternatives(seed, amp):
    """Full nonlinear means at +tau vs -tau. Optional common texture shift."""
    paths = {}
    for label, k in (("fixed", 0.), ("co_shift", -.5)):
        by_sign = []
        for t in (-TAU, TAU):
            pair = U, sc.on_left(U+t, V, amp)
            by_sign.append(np.stack([formed(sc.radiance(seed, u+k*t, V)) for u in pair]))
        paths[label] = by_sign[1]-by_sign[0]
    return paths


def windows(radius):
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    u, v = X[:, None].astype(int)+dx.ravel(), Y[:, None].astype(int)+dy.ravel()
    ok = (u >= 37) & (u < 123) & (v >= 5) & (v < 91)
    for i, shift in enumerate((0, 32)):
        np.testing.assert_array_equal(ok, sc.train_targets()[i, v, u-shift])
    return u, v, ok


def take(data, win, block):
    u, v, ok = (w[block] for w in win)
    a = np.concatenate([data[0, v, u], data[1, v, u-32]], axis=1)
    mask = np.concatenate([ok, ok], axis=1)
    a[~mask] = 0.
    return a


def project(j, nuisance):
    """Residual geometry column after eliminating a normalized nuisance span."""
    norm = np.linalg.norm(nuisance, axis=1, keepdims=True)
    unit = nuisance/np.where(norm == 0, 1., norm)
    q, s, _ = np.linalg.svd(unit, full_matrices=False)
    good = s > s[:, :1]*TOL
    coef = np.einsum("ijk,ij->ik", q, j)*good
    r = j - np.einsum("ijk,ik->ij", q, coef)
    return r, good.sum(axis=1), s[:, -1]/s[:, 0]


def tangent(jac, noise, win, rad, amp):
    models = {"U": []}
    if rad:
        models.update(P=[1, 2], PB=[1, 2, 3, 4], PBX=[1, 2, 3, 4, 5])
    if rad == 3:
        models["PB16"] = [1, 2, 3, 4] + list(range(6, 22))
    arrays = {key: [] for key in models}
    half_error = 0.
    for offset in range(0, len(X), 256):
        b = slice(offset, offset+256)
        a = take(jac if rad == 3 else jac[..., :6], win, b)
        e = take(noise, win, b)
        j = a[..., 0]
        # Translation of the slope origin belongs inside each integrated derivative.
        a[..., 1] -= j*(X[b, None]-X0)
        a[..., 2] -= j*(Y[b, None]-Y0)
        orig = (j*j).sum(axis=1)
        if amp == 0.:
            v, _, _ = project(j, a[..., 5:6])
            half_error = max(half_error, float(np.max(abs(2*(v*v).sum(axis=1)/orig-1))))
        for key, cols in models.items():
            if cols:
                r, rank, ratio = project(j, a[..., cols])
            else:
                r = j
                rank, ratio = np.zeros(len(j)), np.ones(len(j))
            power = (r*r).sum(axis=1)
            weak = power <= TOL*TOL*orig
            info = np.where(weak, 0., power/SIGMA**2)
            step = (r*e).sum(axis=1)/np.where(weak, np.nan, power)
            arrays[key].append(np.column_stack([info, step, rank, ratio]))
    assert half_error <= 1e-7
    return {k: (np.vstack(v).T, len(models[k])) for k, v in arrays.items()}, half_error


def summarize_tangent(block, k, dz, mask):
    (info, step, rank, ratio), n = block
    sd = dz/np.sqrt(np.where(info > 0, info, np.nan))
    valid = (info > 0) & mask
    result = dict(centers=int(mask.sum()), rank_loss=int((mask & (rank < n)).sum()),
                  zero_info=int((mask & ~valid).sum()), min_s_ratio=float(ratio[mask].min()),
                  median_info_px_inv2=float(np.median(info[mask])))
    # Undefined means must never imply success. Keep rank and nonzero counts.
    assert valid.any(), (k, result)
    sm = sd[valid]
    result.update(median_sd_mm=float(np.median(sm)), p95_sd_mm=float(np.quantile(sm, .95)),
                  mean_sd_mm=float(sm.mean()), mean_abs_linear_mm=float(np.sqrt(2/np.pi)*sm.mean()),
                  realized_abs_linear_mm=float(np.mean(np.abs(step[valid]*dz[valid]))))
    return result


def violation(small, large):
    return float(np.max(np.maximum(0., small-large)/np.maximum(small, 1.e-30)))


def analyze(seed, amp, checks):
    mu, jac = map(np.stack, zip(*(image_columns(seed, amp, right) for right in (False, True))))
    epsilon = noise_check(seed, amp, mu)
    if seed == SEEDS.start:
        checks["derivatives_"+str(amp)] = derivative_check(seed, amp, jac)
    paths = alternatives(seed, amp)
    disparity = FB/sc.surface(X, Y, amp)
    dz = 1000*FB/disparity**2
    gap = 1000*2*TAU*FB/(disparity**2-TAU**2)
    rows, tests = [], []
    last, old_dist = {}, {}
    for rad in RADII:
        win = windows(rad)
        count = win[2].sum(axis=1)
        width = 2*rad+1
        current, half = tangent(jac, epsilon, win, rad, amp)
        checks["half_relative"] = max(checks["half_relative"], half)
        prev = None
        for key, block in current.items():
            info = block[0][0]
            if prev is not None:
                checks["nuisance_relative"] = max(checks["nuisance_relative"], violation(info, prev))
            if key in last:
                checks["support_relative"] = max(checks["support_relative"], violation(last[key], info))
            last[key] = prev = info
            for area, mask in MASKS.items():
                result = summarize_tangent(block, key, dz, mask)
                rows.append(dict(seed=seed, amp=amp, area=area, width=width, model=key, **result))
        for label, diff in paths.items():
            norm = np.linalg.norm(take(diff, win, slice(None)), axis=1) / SIGMA
            if label in old_dist:
                assert violation(old_dist[label], norm) <= 1e-7
            old_dist[label] = norm
            pe = ndtr(-norm/2)
            for area, m in MASKS.items():
                tests.append(dict(seed=seed, amp=amp, area=area, width=width, path=label,
                                  centers=int(m.sum()), mean_gap_mm=float(gap[m].mean()),
                                  mean_error=float(pe[m].mean()), fraction_error_le_05=float((pe[m] <= .05).mean()),
                                  mean_risk_bound_mm=float(np.mean(pe[m]*gap[m]))))
        if seed == SEEDS.start and amp == 1.2:
            # A simple sufficient condition for unrestricted smooth texture
            # ambiguity. All taps of the full support are inside the pit.
            ix, iy = np.abs(X-X0)+rad+2+1/3, np.abs(Y-Y0)+rad+2+1/3
            deep = (ix*ix+iy*iy < 256.)
            checks["design"][str(width)] = dict(min_support=int(count.min()), full=int((count == width**2).sum()),
                                               deep_inside=int(deep.sum()))
            assert np.all(~deep | MASKS["inside"])
    assert max(checks[k] for k in ("nuisance_relative", "support_relative", "half_relative")) <= 1e-7
    return rows, tests


def tabulate(rows, factors, values):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in factors), []).append(row)
    out = []
    for group, block in groups.items():
        assert sorted((r["seed"], r["amp"]) for r in block) == [(s, a) for s in SEEDS for a in AMPS]
        out.append(dict(zip(factors, group)) | {
            k: float(np.mean([r[k] for r in block])) for k in values
        })
    return out


def paired(rows, baseline_rows):
    selected = [r for r in rows if r["area"] == "grid" and r["model"] == "PB16"]
    assert len(selected) == 24 and not any(r["zero_info"] for r in selected)
    out = []
    for seed in SEEDS:
        def avg(what, key):
            items = [r[key] for r in what if r["seed"] == seed]
            assert len(items) == 2
            return float(np.mean(items))
        out.append(dict(seed=seed, T_mm=avg(baseline_rows, "grid"),
                        expected_mm=avg(selected, "mean_abs_linear_mm"),
                        realized_mm=avg(selected, "realized_abs_linear_mm")))
    return out


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode("utf8")


def run():
    ref, sources = baseline()
    checks = dict(design={}, half_relative=0., nuisance_relative=0., support_relative=0.)
    rows, tests = [], []
    for seed in SEEDS:
        for amp in AMPS:
            x, y = analyze(seed, amp, checks)
            rows.extend(x)
            tests.extend(y)
        print("checked", seed, flush=True)
    assert len(rows) == 24*2*(1+4+5+4)
    assert len(tests) == 24*2*4*2
    matched = paired(rows, ref)
    checks["PB16_both_below_T"] = sum(max(p["expected_mm"], p["realized_mm"]) < p["T_mm"] for p in matched)
    checks["zero_info_grid"] = sum(r["zero_info"] for r in rows if r["area"] == "grid")
    checks["rank_loss_grid"] = sum(r["rank_loss"] for r in rows if r["area"] == "grid")
    checks["min_s_ratio"] = min(r["min_s_ratio"] for r in rows)
    stats = dict(inputs=sources, checks=checks, T_mm=tabulate(ref, [], list(MASKS))[0],
                 paired=matched)
    stats["tangent"] = tabulate(rows, ["area", "width", "model"], list(rows[0])[9:])
    stats["two_points"] = tabulate(tests, ["area", "width", "path"], list(tests[0])[6:])
    raw = json.dumps(stats, allow_nan=False, indent=2) + "\n"
    return {"tangent.csv": csv_bytes(rows), "two_points.csv": csv_bytes(tests),
            "T.csv": csv_bytes(ref), "summary.json": raw.encode("utf8")}


def check_near(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            check_near(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for v, w in zip(a, b):
            check_near(v, w)
    elif isinstance(a, (float, int)):
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write only absent outputs")
    args = parser.parse_args()
    for name, data in run().items():
        target = HERE/name
        if args.write:
            with target.open("xb") as stream:
                stream.write(data)
            print(name, "written")
        elif data == target.read_bytes():
            print(name, "identical")
        elif name.endswith(".json"):
            check_near(json.loads(data), json.loads(target.read_bytes()))
            print(name, "within tolerance")
        else:
            def parsed(x):
                def number(v):
                    try:
                        return float(v)
                    except ValueError:
                        return v
                return [[number(v) for v in row] for row in csv.reader(io.StringIO(x.decode("utf8")))]
            check_near(parsed(data), parsed(target.read_bytes()))
            print(name, "within tolerance")


if __name__ == "__main__":
    main()
