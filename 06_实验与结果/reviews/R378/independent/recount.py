"""E076 开发集交叉复算。无输入时只做人工自测，真实入口需独立放行。"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path

for thread_option in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                      "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[thread_option] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parents[1]
LOCK = "4eb2b8025d7311399e59fa8e934b167389b05387454c4903c7a5c68cd6285e4e"
TERRAIN = {"reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
           "reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
           "terrain278.py": "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f"}
SGBM = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
SCAN = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
FB = 2073.606492738691 * 0.30156027102057065
CUT = np.s_[408:793, 326:1607]
EPS = 1.e-8  # 毫米，仅比较统计量
ARMS = ("keep", "volume", "window", "plane", "thin", "sheet", "image", "repeat")
MAIN = ("volume", "repeat")
CORE = ("fine", "x4f")
OFFSETS = {"x4": (0, 4), "y4": (4, 0), "x1": (0, 1), "y1": (1, 0),
           "diag1": (1, 1), "anti1": (1, -1)}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def get(path, sha, shape, *keys):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha, "NPZ SHA-256")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        out = []
        for key in keys:
            check(data.files.count(key) == 1, "NPZ key")
            a = data[key]
            check(a.shape == shape and a.dtype.kind in ("b" if key == "q" else "fiu")
                  and a.itemsize <= 8, "NPZ dimensions or type")
            out.append(a)
    return tuple(out)


def read_views(run):
    raw = (REVIEWS.parent / "records/E076/predictions.json").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == LOCK, "E076 lock")
    lock = json.loads(raw)
    config = lock["config"]
    check(tuple(config["arms"]) == ARMS and config["camera"]["base"] * config["camera"]["fx"] == FB,
          "arms or camera")
    views = {}
    for arm in ARMS:
        for t, name in ((0, "init"), (30, "final")):
            path = f"{arm}/{name}_view.npz"
            views[arm, t] = get(run / path, lock["files"][path], (385, 1281), "z", "alpha")
    return views


def read_reference(polar):
    folder = REVIEWS / "R278"
    for name, sha in TERRAIN.items():
        check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha, "terrain SHA-256")
    spec = importlib.util.spec_from_file_location("a_terrain", folder / "terrain278.py")
    terrain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(terrain)
    tt = terrain.masks("A")["lower"]
    shape = (1216, 1936)
    check(tt.shape == shape and tt.dtype == bool, "terrain mask")
    old, = get(polar / "run/predictions/A_30.npz", SGBM, shape, "disparity_px")
    q, z, d = get(polar / "eval/A.npz", SCAN, shape, "q", "depth_m", "disparity_px")
    mask = np.zeros(shape, bool)
    for top in (480, 672):
        mask[top:top+64, 800:1575] = True
    use = q & mask
    check(np.all(np.isfinite(z[use]) & (z[use] > 0) & (d[use] > 0)) and
          np.allclose(FB / z[use].astype(float), d[use], rtol=0, atol=1e-9), "camera closure")
    return Domain((use & tt)[CUT], z[CUT], d[CUT], old[CUT])


def invert(x):
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        y = FB / np.asarray(x, dtype=float)
    return np.where(np.isfinite(y) & (y > 0), y, np.nan)


def measure(error):
    v = error[np.isfinite(error)]
    check(not np.isinf(error).any(), "nonfinite loss")
    n, hit = error.size, v.size
    miss = n-hit
    raw = float(v.mean()*1000) if hit else None
    return dict(n=n, answered=hit, missing=miss, gt1=int((v > 1.).sum()),
                capped_mm=float((np.minimum(v, 1.).sum()+miss)*1000/n) if n else None,
                conditional_mm=raw, full_mm=None if miss else raw)


class Domain:
    """用 tt 上的稠密编号和四像素无效边框定位所有点、边和整段。"""
    def __init__(self, mask, z, d, old):
        self.mask = mask.copy()
        self.z, self.d, old = (v[mask].astype(float) for v in (z, d, old))
        y, x = np.nonzero(mask)
        prior = invert(old)
        valid = np.isfinite(old) & (old > 0)
        check(np.array_equal(valid, np.isfinite(prior)), "invalid SGBM")
        fine = valid & (abs(prior-self.z) <= 1) & (abs(old-self.d) <= 1)
        self.ids = dict(tt=np.arange(y.size), main=np.flatnonzero(valid), fine=np.flatnonzero(fine))
        grid = np.full(mask.shape, -1, dtype=int)
        grid[mask] = self.ids["tt"]
        grid = np.pad(grid, 4, constant_values=-1)

        def neighbor(dy, dx):
            return grid[y+4+dy, x+4+dx]

        right = neighbor(0, 4)
        i = np.flatnonzero(fine & (right >= 0) & fine[right])
        self.edge = i, right[i]
        self.triples = {}
        starts = {}
        for name, (dy, dx) in OFFSETS.items():
            use = np.ones_like(valid)
            r = max(abs(dy), abs(dx))
            for k in range(1, r+1):
                for s in (-k, k):
                    use &= neighbor(dy*s//r, dx*s//r) >= 0
            mid = starts[name] = np.flatnonzero(use)
            self.triples[name] = (neighbor(-dy, -dx)[mid], mid, neighbor(dy, dx)[mid])
        self.anchors = dict(self.ids, x4f=i, **starts, relief=np.concatenate(list(starts.values())))
        self.south = {key: y[idx] >= 672-408 for key, idx in self.anchors.items()}

    def relief(self, residual):
        rows = {key: abs(residual[m] - (residual[l]+residual[r])/2)
                for key, (l, m, r) in self.triples.items()}
        rows["relief"] = np.concatenate(list(rows.values()))
        return rows

    def tabulate(self, errors, success=None):
        out = {}
        for band in ("all", "480", "672"):
            rows = out[band] = {}
            for key, e in errors.items():
                pick = slice(None) if band == "all" else self.south[key] == (band == "672")
                rows[key] = measure(e[pick])
                if success is not None and key in self.ids:
                    rows[key]["hits"] = int(success[self.ids[key]][pick].sum())
        return out

    def score(self, z, alpha):
        z, a = z[self.mask].astype(float), alpha[self.mask]
        d = np.where((a > 0) & (a <= 1), invert(z), np.nan)
        dz = invert(d) - self.z
        hit = (abs(dz) <= 1.) & (abs(d-self.d) <= 1.)
        e = {k: abs(dz[t]) for k, t in self.ids.items()}
        l, r = self.edge
        e["x4f"] = abs(dz[l]-dz[r])
        details = self.relief(dz)
        rows = self.tabulate(dict(e, **details), hit)
        e["relief"] = details["relief"]
        valid = np.isfinite(dz)
        edge_case = ((abs(z-self.z) > 1) != (abs(dz) > 1)) & valid
        rows["roundtrip"] = dict(changed_gt1_tt=int(edge_case.sum()),
                                 changed_hits_fine=int((edge_case & (abs(d-self.d) <= 1))[self.ids["fine"]].sum()))
        return rows, e


def transition(candidate, control):
    both = np.isfinite(candidate) & np.isfinite(control)
    add = np.isfinite(candidate) & ~both
    lost = np.isfinite(control) & ~both
    a, b = candidate[both], control[both]
    pair = np.minimum(1., b)-np.minimum(1., a)
    return dict(both=a.size, added=int(add.sum()), lost=int(lost.sum()),
                new_gt1=int(((a > 1) & (b <= 1)).sum()), fixed_gt1=int(((b > 1) & (a <= 1)).sum()),
                added_gt1=int((candidate[add] > 1).sum()),
                common_gain_mm=float(1000*(b-a).mean()) if a.size else None,
                common_capped_gain_mm=float(1000*pair.mean()) if a.size else None,
                paired_capped_gain_mm=float(1000*pair.sum()/candidate.size) if candidate.size else None)


def gain(a, b, metric="full_mm"):
    return None if None in (a[metric], b[metric]) else b[metric]-a[metric]


def gate(domain, candidate, control):
    (ar, err), (br, base) = candidate, control
    a, b = ar["all"], br["all"]
    full = {k: gain(a[k], b[k]) for k in err}
    cap = {k: gain(a[k], b[k], "capped_mm") for k in err}
    matched = {k: transition(err[k], base[k]) for k in err}
    tests = {k: full[k] is not None and full[k] > EPS for k in CORE}
    tests["relief"] = cap["relief"] is not None and cap["relief"] >= -EPS
    for k in ("main", "tt"):
        tests[k+"_both_complete"] = full[k] is not None
        tests[k+"_full"] = full[k] is not None and full[k] >= -EPS
        tests[k+"_cap"] = cap[k] is not None and cap[k] >= -EPS
        tests[k+"_gt1"] = a[k]["gt1"] <= b[k]["gt1"]
        tests[k+"_no_new"] = not (matched[k]["new_gt1"] or matched[k]["added_gt1"])
    tests["kept"] = a["fine"]["hits"] >= b["fine"]["hits"]
    safe = err["tt"] <= base["tt"]
    i, j = domain.edge
    harmed = (err["x4f"]-base["x4f"])*1000 > EPS
    reverse = int((safe[i] & safe[j] & harmed).sum())
    return dict(passed=all(tests.values()), failed=[k for k, ok in tests.items() if not ok],
                full_gain_mm=full, capped_gain_mm=cap, paired=matched,
                nonworse_endpoints_worse_x4f=reverse)


def stable(two, drift):
    passed = {k: drift[k] is not None and all(
        row["full_gain_mm"][k] is not None and row["full_gain_mm"][k]-drift[k] > EPS
        for row in two) for k in CORE}
    same = two[0]["passed"] == two[1]["passed"]
    return dict(both_exceed_drift=passed, gate_agreement=same,
                stable_pass=all(passed.values()) and same and two[0]["passed"])


def audit(run, polar):
    views = read_views(run)
    domain = read_reference(polar)
    sizes = [domain.anchors[k].size for k in ("tt", "main", "fine", "x4f", "relief")]
    check(sizes == [99156, 75660, 50703, 47778, 570604], "support counts")
    results = {f"{a}{t}": domain.score(*view) for (a, t), view in views.items()}
    rows = {k: item[0] for k, item in results.items()}
    for a, b in (("keep", "thin"), ("keep", "plane"), ("volume", "image"), ("volume", "repeat")):
        check(rows[a+"0"] == rows[b+"0"], "identical initial archives disagree")
    drift = {}
    for k in CORE:
        gap = gain(rows["volume30"]["all"][k], rows["repeat30"]["all"][k])
        drift[k] = abs(gap) if gap is not None else None
    comparisons, stability = {}, {}
    for opponent in ARMS:
        comparisons[opponent+"30_0"] = gate(domain, results[opponent+"30"], results[opponent+"0"])
        if opponent not in MAIN:
            for t in ("0", "30"):
                two = [gate(domain, results[c+t], results[opponent+t]) for c in MAIN]
                for c, row in zip(MAIN, two):
                    comparisons[c+t+"_"+opponent+t] = row
            stability[opponent] = stable(two, drift)
    return dict(lock_sha256_lf=LOCK, flat=domain.tabulate(domain.relief(-domain.z)),
                rows=rows, comparisons=comparisons, drift_mm=drift, stability=stability)


def test():
    ref = np.ones((11, 12))*8.
    mask = np.ones_like(ref, bool)
    full = Domain(mask, ref, FB/ref, FB/ref)
    z = np.ones_like(ref)*8.25
    alpha = np.ones_like(z)
    a = full.score(z, alpha)
    check(a[0]["all"]["x4f"]["n"] == 88 and a[0]["all"]["fine"]["full_mm"] == 250.,
          "flat offset / edge count")
    check(a[0]["all"]["relief"]["n"] == 44+36+110+108+180 and
          a[0]["all"]["relief"]["full_mm"] == 0., "six directions")
    z[:, 4:] = 7.875
    b = full.score(z, alpha)
    c = gate(full, b, a)
    check(c["full_gain_mm"]["fine"] > 0 and "x4f" in c["failed"] and
          c["nonworse_endpoints_worse_x4f"] == 44, "worse edges despite better points")
    blank = full.score(z, alpha*0)
    check(blank[0]["all"]["tt"]["capped_mm"] == 1000. and
          blank[0]["all"]["x4f"]["full_mm"] is None and
          "tt_both_complete" in gate(full, b, blank)["failed"], "missing")
    z1, z2 = ref.copy(), ref.copy()
    z1[0, 0], z2[0, 1] = 9.5, 6.5
    swapped = gate(full, full.score(z1, alpha), full.score(z2, alpha))
    check("tt_no_new" in swapped["failed"] and "tt_gt1" not in swapped["failed"], "new vs net")
    check(full.score(ref + 1., alpha)[0]["all"]["tt"]["gt1"] == 0, "one metre inclusive")
    bad_a = alpha.copy()
    bad_a[0, :4] = [np.nan, -1., 1.1, .1]
    check(full.score(ref, bad_a)[0]["all"]["tt"]["missing"] == 3, "positive alpha up to one")
    mask[0, 1] = False
    cut = Domain(mask, ref, FB/ref, FB/ref)
    check(cut.anchors["x4f"].size == 87 and cut.anchors["x4"].size == 42, "gap in path")
    alpha[0, 1] = 0.
    row = full.score(ref, alpha)[0]["all"]
    check(row["x4"]["missing"] == 1 and row["x4f"]["missing"] == 1, "prediction vs support")
    margin = {"fine": 1., "x4f": 2.}
    fake = {"passed": True, "full_gain_mm": dict(margin)}
    check(not stable([fake, fake], margin)["stable_pass"], "drift equality")
    check(stable([fake, fake], {"fine": .5, "x4f": 1.})["stable_pass"], "above drift")
    print("synthetic checks passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--polar", type=Path)
    options = cli.parse_args()
    if options.run is None and options.polar is None:
        test()
    elif options.run is None or options.polar is None:
        cli.error("provide both --run and --polar")
    else:
        dest = HERE / "audit.json"
        check(not dest.exists(), "output already present")
        data = json.dumps(audit(options.run, options.polar), allow_nan=False, sort_keys=True, indent=1)
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            f.write(data + "\n")
