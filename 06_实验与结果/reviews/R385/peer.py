"""E077 独立核验，仅解出正式左眼 z/alpha、原解视差与参考三项。

python peer.py --lock <锁定批目录> --polar <既有T11根> [--save]
默认复算并核对同目录 peer.json。--save 仅首次锁定，拒绝覆盖。
全部误差和改善量单位 mm，点阈值为 m 与 px，完整均值缺答即空。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FB = 2073.606492738691 * 0.30156027102057065
TOL = 1.e-8  # mm
PRED = "58a08d999a62891ead75f87f0896cdbe80b91279600ff7098835de94e78d53cb"
REF = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
OLD = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
FAMILIES = ("plane", "thin")
INITIAL = ("keep", "volume", "window") + tuple(
    f"{f}_{p}" for f in FAMILIES for p in ("legacy", "local3", "stable", "joint"))
NEW = tuple(f"{f}_{p}" for f in FAMILIES for p in ("joint", "stable"))
FINAL = ("keepA", "keepB") + NEW
ROWS = np.array([480, 672])[:, None, None] + np.arange(64)[None, :, None]
COLS = np.arange(800, 1575)[None, None, :]
SHAPE = (2, 64, 775)
DIRECTIONS = dict(x1=(0, 1, 1), y1=(1, 0, 1), x4=(0, 1, 4),
                  y4=(1, 0, 4), diag1=(1, 1, 1), anti1=(1, -1, 1))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest():
    data = (HERE.parents[1] / "records/E077/predictions.json").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == PRED, "manifest")
    m = json.loads(data)
    require(m["stopped"] is False and len(m["blocks"]) == len(m["orders"]) == 8, "block count")
    require(set(m["initial"]) == set(INITIAL) and m["mapping"] == {k: k for k in FINAL}, "roles")
    same = {k: ("keep" if k.endswith("legacy") else k) for k in INITIAL}
    require(m["equivalent"] == same, "equivalence")
    for block, order in zip(m["blocks"], m["orders"]):
        require(block["order"] == order and sorted(order) == sorted(FINAL), "incomplete block")
    wanted = {f"{arm}/init_view.npz" for arm in INITIAL}
    wanted.update(f"b{i}_{arm}/final_view.npz" for i in range(8) for arm in FINAL)
    files = {k: v for k, v in m["files"].items() if k.endswith(("/init_view.npz", "/final_view.npz"))}
    require(wanted == set(files) and len(files) == 59, "left view list")
    return files


def terrain(reader):
    # 只在两条评分带的半整数像素中心处做整数射线奇偶判别。后画的多边形覆盖前者。
    polys = json.loads((HERE.parent / "R278" / f"reader{reader}.json").read_bytes())["A"]
    inside = np.zeros(SHAPE, bool)
    for label, poly in polys:
        odd = np.zeros(SHAPE, bool)
        for a, b in zip(poly, poly[1:] + poly[:1]):
            (x, y), (u, v) = sorted((a, b), key=lambda p: p[1])
            if y == v:
                continue
            horizontal = (2*(COLS-x)+1)*(v-y)
            crossing = (2*(ROWS-y)+1)*(u-x)
            odd ^= (ROWS >= y) & (ROWS < v) & (horizontal >= crossing)
        inside[odd] = label == "T"
    return inside


def bands(source, name, crop=False):
    a = source[name]
    require(a.shape == ((385, 1281) if crop else (1216, 1936)), "shape " + name)
    if name == "q":
        require(a.dtype == np.bool_, "Q must be boolean")
    else:
        require(a.dtype.kind in "fiu" and a.dtype.itemsize <= 8, "not real " + name)
    part = a[ROWS-408, COLS-326] if crop else a[ROWS, COLS]
    return part.ravel().astype(bool if name == "q" else np.float64)


def stencil(mask, dr, dc, r):
    # 只在单带内部移动。先排除边界，再检验整段 2r+1 个格，最终只取首中尾。
    grid = mask.reshape(SHAPE)
    allowed = grid.copy()
    if dr:
        allowed[:, :r, :] = allowed[:, -r:, :] = False
    if dc:
        allowed[:, :, :r] = allowed[:, :, -r:] = False
    for k in range(1, r+1):
        for s in (-k, k):
            allowed &= np.roll(grid, (s*dr, s*dc), axis=(1, 2))
    i = np.flatnonzero(allowed)
    step = r * (dr*SHAPE[2] + dc)
    return i-step, i, i+step


def setup(root):
    ref, old = root / "eval/A.npz", root / "run/predictions/A_30.npz"
    require(digest(ref) == REF and digest(old) == OLD, "reference/old signatures")
    with np.load(ref, allow_pickle=False) as a:
        q, z, d = (bands(a, k) for k in ("q", "depth_m", "disparity_px"))
    with np.load(old, allow_pickle=False) as a:
        s = bands(a, "disparity_px")
    require(np.all(np.isfinite(z[q]) & (z[q] > 0) & np.isfinite(d[q]) & (d[q] > 0))
            and np.max(abs(d[q] - FB / z[q])) <= 1e-9, "axial reference closure")
    tt = q & terrain(1).ravel() & terrain(2).ravel()
    main = tt & (s > 0) & np.isfinite(s)
    fine = main.copy()
    fine[main] &= (abs(FB / s[main] - z[main]) <= 1) & (abs(s[main] - d[main]) <= 1)
    # 横四只要求两个端点，不能误用整段要求。
    left = np.flatnonzero(fine & np.roll(fine, -4) & (np.arange(fine.size) % SHAPE[2] < SHAPE[2]-4))
    templates = {key: stencil(tt, *delta) for key, delta in DIRECTIONS.items()}
    idx = {k: np.flatnonzero(m) for k, m in (("tt", tt), ("main", main), ("fine", fine))}
    idx["edge"] = left
    idx.update({k: t[1] for k, t in templates.items()})
    idx["relief"] = np.concatenate([t[1] for t in templates.values()])
    ns = {k: [len(i), int(np.count_nonzero(i < tt.size//2)), int(np.count_nonzero(i >= tt.size//2))]
          for k, i in idx.items()}
    require([ns[k][0] for k in ("tt", "main", "fine", "edge", "relief")] ==
            [99156, 75660, 50703, 47778, 570604], "population mismatch")
    return z, d, idx, templates, ns


def read_view(folder, key, files, zref, dref):
    path = folder / key
    require(digest(path) == files[key], "view signature " + key)
    with np.load(path, allow_pickle=False) as a:
        z, alpha = bands(a, "z", True), bands(a, "alpha", True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d = FB / z
    ok = (np.isfinite(z) & (z > 0) & np.isfinite(d) & (d > 0) &
          np.isfinite(alpha) & (alpha > 0) & (alpha <= 1))
    err = np.where(ok, z - zref, np.nan)
    hits = (abs(err) <= 1) & (abs(d - dref) <= 1)
    return err, hits


def summarize(values):
    # 输入为以米计的有符号误差。失访保留在分母里，封顶给足一米。
    u = abs(values)
    ok = np.isfinite(u)
    miss = int(u.size - ok.sum())
    raw = float(u.mean() * 1000) if not miss and u.size else None
    cap = float(np.where(ok, np.minimum(u, 1.), 1.).mean() * 1000) if u.size else None
    return [raw, cap, int(np.count_nonzero(ok & (u > 1))), miss]


def measure(e, hits, idx, templates):
    # 先作逐点带符号残差。高差和起伏的真值误差都可直接用残差作差。
    values = {k: e[idx[k]] for k in ("main", "tt", "fine")}
    i = idx["edge"]
    values["edge"] = e[i+4]-e[i]
    relief = {k: (e[c]-e[l] + (e[c]-e[r])) * .5 for k, (l, c, r) in templates.items()}
    values["relief"] = np.concatenate(list(relief.values()))
    out = {k: summarize(v) for k, v in values.items()}
    out["hits"] = int(hits[idx["fine"]].sum())
    out["six_cap"] = [summarize(v)[1] for v in relief.values()]
    out["bands"] = []
    for first in (True, False):
        row = []
        for k, metric in (("fine", 0), ("edge", 0), ("main", 0), ("tt", 0), ("relief", 1)):
            use = (idx[k] < e.size//2) == first
            row.append(summarize(values[k][use])[metric])
        out["bands"].append(row)
    return out


def compare(a, b, rows, errors, idx):
    # 按候选减对手检查是否退步，显示的两项增益则取对手减候选。
    x, y = rows[a], rows[b]
    u, v = errors[a], errors[b]
    failed = []
    def check(valid, name):
        if not valid:
            failed.append(name)

    gains = []
    for k in ("fine", "edge"):
        left, right = x[k][0], y[k][0]
        gain = None if left is None or right is None else right-left
        gains.append(gain)
        check(gain is not None and gain > TOL, k)
    check(x["hits"] >= y["hits"], "hits")
    check(x["relief"][1] - y["relief"][1] <= TOL, "relief")
    additions = []
    for k in ("main", "tt"):
        check(x[k][3] == y[k][3] == 0, k + ".complete")
        check(x[k][0] is not None and y[k][0] is not None and x[k][0] - y[k][0] <= TOL, k + ".mae")
        check(x[k][1] - y[k][1] <= TOL, k + ".cap")
        check(x[k][2] <= y[k][2], k + ".over")
        p, q = abs(u[idx[k]]), abs(v[idx[k]])
        new = int(np.count_nonzero((p > 1.) & (q <= 1.)))
        additions.append(new)
        check(not new, k + ".new")
    i = idx["edge"]
    c, d, r, s = u[i], u[i+4], v[i], v[i+4]
    common = np.isfinite(c) & np.isfinite(d) & np.isfinite(r) & np.isfinite(s)
    da, db = (abs(c)-abs(r))*1000, (abs(d)-abs(s))*1000
    dw = (abs(d-c)-abs(s-r))*1000
    reversals = [int(np.count_nonzero(common & (da <= t) & (db <= t) & (dw > t)))
                 for t in (0., TOL)]
    reversals.append(int(np.count_nonzero(common & (da < -TOL) & (db < -TOL) & (dw > TOL))))
    return dict(gain=gains, failed=failed, above=None, new=additions, reversal=reversals,
                common_edge=int(common.sum()))


def jitter(rows):
    by_block = []
    for i in range(8):
        row = []
        for k in ("fine", "edge"):
            a, b = [rows[f"b{i}_keep{suffix}"][k][0] for suffix in "AB"]
            row.append(None if a is None or b is None else abs(a-b))
        by_block.append(row)
    return by_block, [max(v) if None not in v else None for v in zip(*by_block)]


def aggregate(pairs):
    # 同时压过两对手的误差增益，等价于逐项压过两者更好值。
    report = {}
    for role in NEW:
        controls = {"better_keep": ["keepA", "keepB"]}
        if role.endswith("_joint"):
            controls["stable"] = [role.replace("_joint", "_stable")]
        for label, arms in controls.items():
            cases = []
            for i in range(8):
                group = [pairs[f"b{i}_{role}/b{i}_{other}"] for other in arms]
                protected = all(not rec["failed"] for rec in group)
                beats = [all(rec["above"][j] for rec in group) for j in (0, 1)]
                cases.append([protected, *beats, protected and all(beats)])
            report[f"{role}/{label}"] = [sum(c) for c in zip(*cases)]
    return report


def run(lock, polar):
    files = manifest()
    zref, dref, idx, templates, counts = setup(polar)
    rows, errors, pairs = {}, {}, {}

    def load(role, phase):
        e, hits = read_view(lock, f"{role}/{phase}_view.npz", files, zref, dref)
        rows[role] = measure(e, hits, idx, templates)
        errors[role] = e

    def record(a, b):
        key = f"{a}/{b}"
        require(key not in pairs and a != b, "duplicate comparison")
        pairs[key] = compare(a, b, rows, errors, idx)

    for name in INITIAL:
        load(name, "init")
    for role in INITIAL:
        if role != "keep":
            record(role, "keep")
    for family in FAMILIES:
        legacy = family + "_legacy"
        require(rows[legacy] == rows["keep"] and
                np.array_equal(errors[legacy], errors["keep"], equal_nan=True), "legacy differs")
        joint = family + "_joint"
        for alternative in (legacy, family + "_local3", family + "_stable", "volume", "window"):
            record(joint, alternative)
    errors.clear()
    # 分块保留残差用于反转统计。先计算配对量，再统一施加全八组波动线。
    for i in range(8):
        prefix = f"b{i}_"
        for role in FINAL:
            load(prefix + role, "final")
        for role in NEW:
            for ctl in ("keepA", "keepB"):
                record(prefix + role, prefix + ctl)
        for family in FAMILIES:
            record(prefix + family + "_joint", prefix + family + "_stable")
        errors.clear()
    differences, drift = jitter(rows)
    for key, comparison in pairs.items():
        if key.startswith("b"):
            comparison["above"] = [g is not None and h is not None and g > h+TOL
                                   for g, h in zip(comparison["gain"], drift)]
    require(len(rows) == 59 and len(pairs) == 100, "table coverage")
    return dict(
        study="E077", predictions_sha256=PRED, verified_views=len(files), tolerance_mm=TOL,
        columns=dict(
            n=["pooled", "480", "672"],
            metrics=["complete_mm", "cap_mm", "gt1m_answered", "missing"],
            bands=["fine_mm", "edge_mm", "main_mm", "tt_mm", "relief_cap_mm"],
            six_cap=list(DIRECTIONS), gain=["fine_mm", "edge_mm"], new=["main", "tt"],
            reversal=["exact", "tolerance", "both_strictly_better_tolerance"],
            blocks_passed=["protection", "fine_above", "edge_above", "all"]),
        n=counts, rows=rows, keep_abs_mm=differences, drift_mm=drift,
        pairs=pairs, blocks_passed=aggregate(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--polar", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = run(args.lock, args.polar)
    output = HERE / "peer.json"
    if args.save:
        raw = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
        with output.open("xb") as target:
            target.write((raw+"\n").encode("utf-8"))
    else:
        require(report == json.loads(output.read_bytes()), "locked report mismatch")
    print("verified", len(report["rows"]), len(report["pairs"]), digest(output))
