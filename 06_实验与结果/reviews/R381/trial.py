"""R381 frozen artificial cases. Only this harness knows the generating geometry."""

import json
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[2]/"05_算法代码"/"ellipsoid_gs"))
import conflict79 as ac
import field

RIG = field.Rig(40, 9, 100., 100., 16., 4., 1.)
CASES = ("retreat", "wrong", "correct", "period4", "period6")
MODES = ("keep", "independent", "all", "flat", "staged")


def fixture(name, truth):
    """Return left column before the coordinate offset, d, sxL, sxR, alpha, gray."""
    if name == "retreat":
        vals = [(10+2*j, 2 + 0.3*j + (0 if truth else 2), 1.8, 1.6, 0.85, c)
                for j, c in enumerate((0.85, 0.55, 0.30))]
    elif name in ("correct", "wrong"):
        vals = [(16, 5 if truth or name == "correct" else 4, 1.5, 1.5, 0.9, 0.9),
                (13, 3, 1.6, 1.5, 0.8, 0.6),
                (10, 1, 2, 1.6, 0.8, 0.35) if truth else (10, 2, 1.4, 2.2, 0.8, 0.35)]
    elif name in ("period4", "period6"):
        vals = [(4+6*j, 7 if truth else 2, 1.5, 1.5, 0.85, 0.7) for j in range(5)]
    else:
        raise KeyError(name)
    return np.array(vals, dtype=float)


def plane(values):
    n = len(values)
    x = np.c_[values[:, 0]+4, values[:, 1], np.log(values[:, 2:4])]
    return ac.Screen(x, np.full(n, 4.), np.ones(n), np.zeros((n, 2)),
                     values[:, 4], values[:, 5])


def lineage(n):
    return dict(id=7+3*np.arange(n, dtype=np.int64),
                parent=np.full(n, -1, np.int64), born=np.zeros(n, np.int64))


def generate(values, eye, x):
    """Separate scalar integration of the targets, near to far, no optimized code."""
    layers = []
    for u, d, l, r, alpha, gray in values:
        width = r if eye else l
        density = -np.log1p(-alpha)*np.exp(-0.5*((x-u+eye*d)/width)**2)
        layers.append((d, density, gray))
    ends = sorted({z+a for z, _, _ in layers for a in (-0.5, 0.5)}, reverse=True)
    T, light, depth = 1., 0., 0.
    for upper, lower in zip(ends, ends[1:]):
        active = [(d, q, c) for d, q, c in layers
                  if d-0.5 <= lower and d+0.5 >= upper]
        total = sum(q for _, q, _ in active)
        if total:
            absorbed = T*(-np.expm1(-total*(upper-lower)))
            light += absorbed*sum(q*c for _, q, c in active)/total
            depth += absorbed*sum(q*100/d for d, q, _ in active)/total
            T -= absorbed
    return light, depth/(1-T) if 1-T > 1e-6 else np.nan


def observations(name):
    true = fixture(name, True)
    spans = ((10, 22), (6, 18)) if name.startswith("period") else ((0, 26), (-2, 24))
    images, masks = [], []
    noise = 0.008 if name == "retreat" else 0.
    rng = np.random.default_rng(381)
    for eye, (start, stop) in enumerate(spans):
        image = np.zeros((RIG.height, RIG.width))
        mask = np.zeros_like(image, bool)
        for x in range(start, stop+1):
            mask[4, x+4] = True
            image[4, x+4] = generate(true, eye, x)[0]
        if noise:
            image[mask] += rng.normal(0, noise, mask.sum())
        masks.append(mask)
        images.append(image)
    return ac.Rays.from_images(images, masks), noise


def plain_state(data):
    return {k: v.tolist() for k, v in data.items()}


def predict(name, mode):
    rays, noise = observations(name)
    start = plane(fixture(name, False))
    state = ac.lift(RIG, start, 0.995, lineage(len(start.x)))
    options = dict(noise=noise, dmax=6 if name == "period6" else 4, budget=60)
    t = time.perf_counter()
    if mode == "flat":
        # Start directly with the analytic 2-D input. No lift, rho or 3-D decision.
        decision = ac.solve(start, rays, mode="staged", **options)
        readback = decision.proposal
    else:
        stored, decision = ac.update(RIG, state, rays, mode=mode, **options)
        screen, _ = ac.from_field(RIG, stored)
        readback = screen.x
    seconds = time.perf_counter()-t
    obs = decision.audit
    assert obs["eval"] <= options["budget"]
    return dict(mode=mode, action=decision.tag, count=obs["eval"],
                jac_columns=obs["jac_columns"], moves=obs["moves"],
                lost=obs["lost"], lost_stationary=obs["lost_stationary"],
                sse=obs["sse"], initial=obs["initial_sse"],
                reload=obs.get("reload_error"), x=readback.tolist(),
                visibility=decision.after.visibility.min(axis=1).tolist(),
                seed=obs.get("seed"), bounds=obs["bounds"],
                group=obs["group"], trials=obs["trials"], scan=obs["scan"]), seconds


def measure(name, row):
    true = fixture(name, True)
    guess = np.array(row["x"])
    d = guess[:, 1]
    e = d-true[:, 1]
    depth_error = 100/d-100/true[:, 1]
    rays, _ = observations(name)
    params = plane(fixture(name, False))
    frame = ac.render(params, guess, rays)
    den = frame.weights.sum(axis=0)
    z = np.divide((100/d) @ frame.weights, den,
                  out=np.full_like(den, np.nan), where=den > 1e-6)
    target = np.array([generate(true, eye, x-4)[1]
                       for eye, x in zip(rays.eye, rays.xy[0], strict=True)])
    valid = np.isfinite(target)
    edges = valid[1:] & valid[:-1] & (np.diff(rays.eye) == 0)
    dz = z-target

    def count(err):
        finite = np.isfinite(err)
        return dict(n=len(err), missing=int((~finite).sum()),
                    over_m=int(np.sum(finite & (abs(err) > 1))),
                    mae_m=float(np.mean(abs(err))) if finite.all() else None,
                    capped_m=float(np.mean(np.where(finite, np.minimum(1, abs(err)), 1.))))

    return dict(mae_px=float(abs(e).mean()), worst_px=float(abs(e).max()),
                pair_px=float(np.ptp(e)), pair_m=float(np.ptp(depth_error)),
                ray=count(dz[valid]), edge=count(np.diff(dz)[edges]))


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    results, costs = {}, {}
    for name in CASES:
        results[name], costs[name] = {}, {}
        for mode in MODES:
            results[name][mode], costs[name][mode] = predict(name, mode)

    # All predictions exist before geometry scoring. No references in solve().
    for name, table in results.items():
        for mode, row in table.items():
            m = row["metrics"] = measure(name, row)
            print(name, mode, row["action"], row["count"], row["jac_columns"],
                  *(round(x, 7) for x in [row["sse"], m["mae_px"], m["worst_px"], m["pair_px"]]))
        print("screen difference", np.max(abs(np.array(table["flat"]["x"])-table["staged"]["x"])))
    print("wall seconds", json.dumps({name: sum(v.values()) for name, v in costs.items()}))
    path = BASE/"results.json"
    if sys.argv[1:] == ["--freeze"]:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(results, out, allow_nan=False, ensure_ascii=False, indent=1)
            out.write("\n")
    elif sys.argv[1:]:
        raise SystemExit("首轮独占写入用 --freeze，默认仅核对")
    else:
        replay_check(json.loads(path.read_text("utf-8")), results)
        print("replay OK")


def replay_check(saved, current):
    if isinstance(saved, dict):
        assert saved.keys() == current.keys()
        for key in saved:
            replay_check(saved[key], current[key])
    elif isinstance(saved, list):
        for a, b in zip(saved, current, strict=True):
            replay_check(a, b)
    elif isinstance(saved, float):
        assert np.isclose(saved, current, atol=1e-8, rtol=1e-8), (saved, current)
    else:
        assert saved == current


if __name__ == "__main__":
    main()
