"""R273. Separate synthesis, prediction and scoring. No external inputs."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

import upstream as alg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "local" / "R273"
SCENES = range(6)


def digest(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def prepare():
    from scene.generator import render
    CACHE.mkdir(parents=True, exist_ok=True)
    for i in SCENES:
        images, _ = render(i)
        np.save(CACHE / f"images{i}.npy", images, allow_pickle=False)
        print(i, digest(images))


def write_csv(name, rows):
    with (CACHE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def predict():
    """The scene module is not loaded at prediction time."""
    timings = []
    for i in SCENES:
        images = np.load(CACHE / f"images{i}.npy", allow_pickle=False)
        images.setflags(write=False)
        inputs = digest(images)
        for stress in (0, 1):
            result = {"input": inputs}
            for arm in alg.ARMS:
                t = perf_counter()
                item = alg.reconstruct(images, arm=arm, stress=bool(stress))
                elapsed = perf_counter() - t
                timings.append(dict(scene=i, stress=stress, arm=arm, seconds=f"{elapsed:.6f}"))
                d, t_sel = item["disparity"], item["transmission"]
                assert np.all(np.isin(d, alg.D))
                assert np.isfinite(t_sel).all() and t_sel.min() >= 0 and t_sel.max() <= 1
                if arm == "none":
                    np.testing.assert_array_equal(d, item["seed"])
                result[arm] = d
                np.testing.assert_array_equal(result["none"], item["seed"])
                result[arm + "_T"] = t_sel
                if arm == "gauss2":
                    c = item["cloud"]
                    assert np.all(np.linalg.eigvalsh(c.cov) > 0.)
                    np.testing.assert_allclose(14.4 / c.xyz[:, :, 0, 2], d)
                    np.savez(CACHE / f"cloud{i}_{stress}.npz", **vars(c))
                    direct = alg.reconstruct(images, arm=arm, stress=bool(stress), direct=True)
                    np.testing.assert_array_equal(direct["disparity"], d)
                    delta = np.max(np.abs(direct["transmission"] - t_sel))
                    assert delta < 1.e-11
                    print(i, stress, "direct check", float(delta), flush=True)
            np.savez(CACHE / f"prediction{i}_{stress}.npz", **result)
    write_csv("timings.csv", timings)


def load(i, stress):
    from scene.generator import render
    images, truth = render(i)
    with np.load(CACHE / f"prediction{i}_{stress}.npz", allow_pickle=False) as p:
        assert digest(images) == str(p["input"])
        out = {name: p[name][..., 4:52, 18:86] for name in p.files if name != "input"}
    out.update({k: v[..., 4:52, 18:86] for k, v in truth.items()})
    assert out["edge"].shape == (48, 68) and out["visible"].shape == (2, 48, 68)
    return out


def mae(x):
    return float(np.mean(x)) if x.size else ""


def metrics(data, label, stress):
    truth = data["disparity"]
    seed_err = np.abs(data["none"] - truth)
    vis = data["visible"]
    count = vis.sum(axis=0)
    groups = {"all": np.ones_like(truth, bool), "edge": data["edge"],
              "one": count == 1, "both": count == 2, "neither": count == 0}
    for arm in alg.ARMS:
        d = data[arm]
        error = np.abs(d - truth)
        z_error = np.abs(14.4 / d - 14.4 / truth)
        hidden = data[arm + "_T"] < .5
        for group, keep in groups.items():
            e, z, init = error[keep], z_error[keep], seed_err[keep]
            fine, old_bad, bad = init <= .5, init > 1, e > 1
            lost, fixed = (bad & ~old_bad).sum(), (old_bad & ~bad).sum()
            assert bad.sum() == old_bad.sum() - fixed + lost
            yield dict(stress=stress, scene=label, area=group, arm=arm, n=e.size,
                       mae_px=mae(e), mae_m=mae(z), bad=bad.sum(), seed_bad=old_bad.sum(),
                       fixed=fixed, lost=lost, net=fixed - lost, fine_n=fine.sum(),
                       fine_mae_px=mae(e[fine]), fine_mae_m=mae(z[fine]),
                       fine_lost=(e[fine] > .5).sum(), fine_bad=bad[fine].sum(),
                       occluded_eyes=(~vis[:, keep]).sum(),
                       missed=(~hidden & ~vis)[:, keep].sum(),
                       false_hidden=(hidden & vis)[:, keep].sum())


def decisions(rows):
    """Pass/fail uses full precision; no threshold on the stress experiment."""
    def get(i, area, arm):
        return next(r for r in rows if r["scene"] == i and r["area"] == area and r["arm"] == arm)

    def val(row, col):
        return float(row[col]) if row[col] != "" else float("nan")

    for opponent in ("none", "box2", "tent2"):
        ratio = val(get("pool", "one", "gauss2"), "mae_px") / val(get("pool", "one", opponent), "mae_px")
        wins = sum(val(get(i, "one", "gauss2"), "mae_px") < val(get(i, "one", opponent), "mae_px")
                   for i in range(2, 6))
        g, o = get("pool", "all", "gauss2"), get("pool", "all", opponent)
        delta = val(g, "fine_mae_px") - val(o, "fine_mae_px")
        ok = ratio <= .9 and g["bad"] < o["bad"] and delta <= .02 and wins >= 3
        yield dict(opponent=opponent, one_ratio=f"{ratio:.10f}", bad_delta=g["bad"]-o["bad"],
                   fine_delta=f"{delta:.10f}", wins=wins, passed=int(ok))


def score():
    rows = []
    for stress in (0, 1):
        group = [load(i, stress) for i in SCENES]
        pooled = {k: np.concatenate([q[k] for q in group], axis=-1) for k in group[0]}
        for i, data in enumerate(group):
            rows.extend(metrics(data, i, stress))
        rows.extend(metrics(pooled, "pool", stress))
    gates = list(decisions([r for r in rows if r["stress"] == 0]))
    write_csv("scores.csv", [{k: f"{v:.10f}" if isinstance(v, float) else v for k, v in r.items()}
                             for r in rows])
    write_csv("gates.csv", gates)
    for row in gates:
        print(row)
    for name in ("scores.csv", "gates.csv"):
        original = HERE / name
        if original.exists():
            assert original.read_bytes().replace(b"\r\n", b"\n") == (CACHE / name).read_bytes()
            print("reproduced", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "predict", "score"])
    action = parser.parse_args().action
    {"prepare": prepare, "predict": predict, "score": score}[action]()
    try:
        from psutil import Process
        print("peak working set (MiB)", Process().memory_info().peak_wset / 2**20)
    except (ImportError, AttributeError):
        pass
