"""Whole-ellipsoid decisions on old and fresh synthetic images, CPU only."""
from pathlib import Path
import runpy
import sys
from statistics import median
import numpy as np

HERE = Path(__file__).resolve().parent
extra = runpy.run_path(str(HERE/"delivery.py"))
grid, lab, ray = extra["grid"], extra["lab"], extra["ray"]


def batch():
    held = grid["held_images"]()
    for name in lab["NAMES"]:
        cam, clean = lab["images"](name)
        for seed in range(3880, 3890):
            yield name, seed, cam, lab["noisy"](clean, seed)
    for name in held:
        yield name, -1, ray.Camera(), held[name]
    for d in (30, 240):
        for rho in (.5, .9, .999):
            cam, clean = extra["observe"](d, rho)
            for seed in range(3980, 3985):
                yield f"{d}_{rho}", seed, cam, lab["noisy"](clean, seed)


def predict(cam, obs):
    thin, full, ewa = [ray.estimate(cam, obs, m) for m in ("thin", "ray", "ewa")]
    sr = ray.separate(cam, obs)
    results = []
    for symmetric in (False, True):
        base = ray.limited(cam, obs, ewa, symmetric)
        fit, idx, a, b, free = ray.tier(obs, base, thin, full, sr)
        label = "flat0" if symmetric else "from_ewa"
        status = ("PRIOR_0", "PRIOR_1", "MEASURED_CANDIDATE")[idx]
        state = extra["verify"](cam, obs, fit, status)
        calls = sum(m["calls"] for m in (base, thin, full, ewa, sr))
        results.append((label, state, idx, a, b, int(free), base["chi"], calls))
    single, status = ray.choose(obs, full, thin, ewa)
    state = extra["verify"](cam, obs, single, status if single is full else "ewa")
    if single is full:
        assert np.isfinite(state[2])
    calls = sum(m["calls"] for m in (thin, full, ewa))
    results.append(("direct", state, 2 if single is full else -1, None, b, int(free), None, calls))
    return results


def score(name, seed, methods):
    if name in lab["NAMES"]:
        cam, m, cov = lab["fixture"](name)
    elif name in grid["HIDDEN"]:
        cam, m, cov = grid["held_scene"](name)
    else:
        d, r = name.split("_")
        cam, m, cov = extra["scene"](int(d), float(r))
    def stats(c, xyz):
        slope = np.linalg.solve(c[:2, :2], c[:2, 2])
        j = cam.matrix(xyz)
        s = ray.project(j @ c @ j.T)
        return slope, c[2, 2]-slope @ c[:2, 2], s[-1]*s[1]/s[0]
    g, v, p = stats(cov, m)
    for label, state, idx, a, b, free, chi, calls in methods:
        xyz, mat, err, rms = state
        gt, vt, pt = stats(mat, xyz)
        row = dict(case=name, seed=seed, arm=label, level=idx,
                   t01="" if a is None else a, t12=b, eligible=free,
                   chi0="" if chi is None else chi, calls=calls, reload=err, photo=rms,
                   relcov=np.linalg.norm(mat-cov)/np.linalg.norm(cov),
                   relv=abs(vt/v-1), dg=np.linalg.norm(gt-g), center_mm=np.linalg.norm(xyz-m)*1e3,
                   match_px=abs(pt-p))
        yield {k: format(x, ".10g") if isinstance(x, (float, np.floating)) else x
               for k, x in row.items()}


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    data = {}
    for name, seed, cam, obs in batch():
        data[name, seed] = predict(cam, obs)
        if seed in (-1, 3889, 3984):
            print(name, "done", flush=True)
    rows = [row for k, v in data.items() for row in score(*k, v)]
    assert len(rows) == 402
    grid["check"](HERE/"tier.csv", rows, bool(sys.argv[1:]))
    print("M2 counts from_ewa flat0 direct eligible, main M1 count, medians v mm T01 T12")
    for name in dict.fromkeys(k[0] for k in data):
        block = [r for r in rows if r["case"] == name]
        primary = [r for r in block if r["arm"] == "from_ewa"]
        print(name, *[sum(r["level"] == 2 and r["arm"] == method for r in block)
                      for method in ("from_ewa", "flat0", "direct")],
              sum(r["eligible"] for r in primary), sum(r["level"] == 1 for r in primary),
              *(f"{median(float(r[k]) for r in primary):.5g}"
                for k in ("relv", "center_mm", "t01", "t12")))
    print("reload", max(float(r["reload"]) for r in rows))


if __name__ == "__main__":
    main()
