"""E080 独立复算，按 R333、R359 及 R278 定义，参考 R385 的验签和残差法。

--test 只查公开预测清单及人工夹具。实测另需 --lock 和 --polar。
--save 首次独占写入 peer.json，否则重算与已存结果逐字节核对。
只读封签左眼 z、alpha，原视差与原参考的 q、轴深、视差。计算中用 m。
触达由已答深度的实际变化或作答状态翻转定义，不能充当新核投影足迹。
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRED = "40ec90924f4f9d88019481d365dda8ae7aba8b0e6065a693832509892dc11886"
REF = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
OLD = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
ANNOTATIONS = (
    "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c")
FX, BASE = 2073.606492738691, 0.30156027102057065
FB = FX * BASE
TOL = 1e-8  # mm
START = "keep guard ncc joint flat front color ncc_raw".split()
END = ["keepA", "keepB"] + START[1:]
SHAPE = (2, 64, 775)
HALF = 64 * 775
STEPS = dict(x4=(0, 1, 4), y4=(1, 0, 4), x1=(0, 1, 1),
             y1=(1, 0, 1), diag1=(1, 1, 1), anti1=(1, -1, 1))
POINTS = ("main", "tt", "fine")
DETAIL = ("fine", "edge")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def signed_json(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(data).hexdigest() == expected, "JSON signature " + path.name)
    return json.loads(data)


def manifest():
    m = signed_json(HERE.parents[1] / "records/E080/predictions.json", PRED)
    cfg, entries = m["config"], m["files"]
    check(m["id"] == "E080" and m["schema"] == "E080.predictions.v1" and
          m["stopped"] is False and m["action"]["nonempty"] and m["action"]["actual"] > 0,
          "not a complete active run")
    check(cfg["roles"] == START and cfg["steps"] == 30 and cfg["seed"] == 62 and
          cfg["camera"] == dict(fx=FX, fy=FX, base=BASE, cx=640.2096481323242,
                               cy=192.08238983154297, width=1281, height=385), "protocol")
    check(m["equivalent"] == {k: k for k in START} and set(m["initial"]) == set(START)
          and m["mapping"] == {k: k for k in END}, "aliases")
    check(len(m["orders"]) == len(m["blocks"]) == 8 and
          m["independent_runs"] == m["distinct_traces"] == 72, "replication count")
    wanted = {k: k+"/init_view.npz" for k in START}
    for i, b in enumerate(m["blocks"]):
        order = END.copy()
        random.Random(78100+i).shuffle(order)
        check(order == b["order"] == m["orders"][i] and
              b["block_sha256"] == entries[f"b{i}.json"] and
              set(b["stats"]) == set(END), "block order or roster")
        for arm in END:
            key = f"b{i}_{arm}"
            check(b["stats"][arm]["sha"] == entries[key+"/complete.json"], "receipt link")
            wanted[key] = key+"/final_view.npz"
    check(len(wanted) == 80 and set(wanted.values()) ==
          {k for k in entries if k.endswith(("/init_view.npz", "/final_view.npz"))},
          "unexpected view names")
    return {role: (name, entries[name]) for role, name in wanted.items()}


def read(path, expected, keys, crop=False):
    # 在同一已验签文件句柄上解压指定字段，先按带切片再提升到双精度。
    out = []
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "NPZ signature " + path.name)
        f.seek(0)
        with np.load(f, allow_pickle=False) as src:
            for name in keys:
                a = src[name]
                check(a.shape == ((385, 1281) if crop else (1216, 1936)), "shape " + name)
                check(a.dtype == bool if name == "q" else
                      a.dtype.kind in "iuf" and a.dtype.itemsize <= 8, "type " + name)
                x = 800 - (326 if crop else 0)
                y = 480 - (408 if crop else 0)
                bands = np.stack([a[j:j+64, x:x+775] for j in (y, y+192)])
                check(bands.shape == SHAPE, "selection")
                out.append(bands.ravel().astype(bool if name == "q" else np.float64))
    return out


def paint(polygons, xs, ys):
    # 有向绕数。半整数像素中心，边的下端点不计入，恰落交点按其右侧计。
    t = np.zeros((len(ys), len(xs)), bool)
    u, v = 2*xs[None, :]+1, 2*ys[:, None]+1
    for label, poly in polygons:
        winding = np.zeros_like(t, dtype=np.int32)
        for (x, y), (a, b) in zip(poly, poly[1:]+poly[:1]):
            if y == b:
                continue
            sign = 1 if b > y else -1
            crossed = sign * ((u-2*x)*(b-y) - (v-2*y)*(a-x)) >= 0
            winding += sign * (crossed & (v > 2*min(y, b)) & (v < 2*max(y, b)))
        t[winding != 0] = label == "T"
    return t.ravel()


def offsets(mask, dy, dx, r):
    # 枚举单带整段，半径四的起伏要求九个位置都在地形参考域。
    h, w = mask.shape[-2:]
    y, x = r*abs(dy), r*abs(dx)
    valid = np.ones((mask.shape[0], h-2*y, w-2*x), bool)
    for i in range(-r, r+1):
        valid &= mask[:, y+i*dy:h-y+i*dy, x+i*dx:w-x+i*dx]
    band, row, col = np.nonzero(valid)
    mid = (band*h+row+y)*w+col+x
    step = r*(dy*w+dx)
    return mid-step, mid, mid+step


def edges(fine):
    # 横四只需要两端，不跨行、带，不要求中间点。
    band, row, x = np.nonzero(fine[:, :, :-4] & fine[:, :, 4:])
    return (band*fine.shape[1]+row)*fine.shape[2]+x


def population(root):
    q, z, d = read(root/"eval/A.npz", REF, ("q", "depth_m", "disparity_px"))
    old, = read(root/"run/predictions/A_30.npz", OLD, ("disparity_px",))
    check(q.any() and np.all(np.isfinite(z[q]) & (z[q] > 0) & np.isfinite(d[q]) & (d[q] > 0))
          and np.max(abs(d[q]-FB/z[q])) <= 1e-9, "reference closure")
    tt = q.copy()
    for j, sha in enumerate(ANNOTATIONS, 1):
        polygons = signed_json(HERE.parent/"R278"/f"reader{j}.json", sha)["A"]
        tt &= paint(polygons, np.arange(800, 1575, dtype=np.int64),
                    np.r_[480:544, 672:736].astype(np.int64))
    main = tt & np.isfinite(old) & (old > 0)
    fine = main.copy()
    fine[main] = (abs(old[main]-d[main]) <= 1) & (abs(FB/old[main]-z[main]) <= 1)
    ix = dict(tt=np.flatnonzero(tt), main=np.flatnonzero(main), fine=np.flatnonzero(fine),
              edge=edges(fine.reshape(SHAPE)))
    st = {k: offsets(tt.reshape(SHAPE), *s) for k, s in STEPS.items()}
    ix.update({k: c for k, (_, c, _) in st.items()})
    ix["relief"] = np.concatenate([ix[k] for k in STEPS])
    totals = {k: [int(v.size), int((v < HALF).sum()), int((v >= HALF).sum())] for k, v in ix.items()}
    check([totals[k][0] for k in ("main", "tt", "fine", "edge", "relief")] ==
          [75660, 99156, 50703, 47778, 570604], "incorrect population")
    return z, d, ix, st, totals


def decode(z, alpha, zref, dref):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        disp = FB/z
    ok = (np.isfinite(z) & (z > 0) & np.isfinite(disp) & (disp > 0) &
          np.isfinite(alpha) & (alpha > 0) & (alpha <= 1))
    e = np.where(ok, z-zref, np.nan)
    return dict(z=z, a=alpha, ok=ok, e=e, hits=ok & (abs(e) <= 1) & (abs(disp-dref) <= 1))


def summarize(e):
    v = abs(e)
    valid = np.isfinite(v)
    missing = int((~valid).sum())
    over = int((v[valid] > 1).sum())
    mae = float(1000*v[valid].mean()) if valid.any() else None
    cap = float(1000*np.where(valid, np.minimum(v, 1), 1).mean()) if v.size else None
    return [None if missing else mae, cap, over, missing, over+missing, mae]


def partitions(indices):
    return slice(None), indices < HALF, indices >= HALF


def measure(view, ix, st):
    e = view["e"]
    values = {k: e[ix[k]] for k in POINTS}
    i = ix["edge"]
    values["edge"] = e[i+4]-e[i]
    contrast = {k: e[c]-.5*(e[l]+e[r]) for k, (l, c, r) in st.items()}
    values["relief"] = np.concatenate(list(contrast.values()))
    # 每项先合并后单带。合计起伏按所有地址和方向等权，并非六个均值的等权平均。
    row = {k: [summarize(v[t]) for t in partitions(ix[k])] for k, v in values.items()}
    row["hits"] = [int(view["hits"][ix["fine"][t]].sum()) for t in partitions(ix["fine"])]
    row["six"] = {k: summarize(v) for k, v in contrast.items()}
    return row


def count(*masks):
    return [int(np.count_nonzero(m)) for m in masks]


def contact(u, v, ix):
    """只比较同阶段 guard 和对手的读出。两个均失访时不把无意义数值差计为改变。"""
    both = u["ok"] & v["ok"]
    gained, lost = u["ok"] & ~v["ok"], v["ok"] & ~u["ok"]
    zchange = both & (u["z"] != v["z"])
    switched = zchange | gained | lost
    alpha_only = both & ~zchange & (u["a"] != v["a"])
    dz = np.zeros_like(u["z"])
    dz[both] = 1000*(u["z"][both]-v["z"][both])
    delta = 1000*(abs(v["e"])-abs(u["e"]))
    output = {}
    for k in POINTS:
        rows = []
        for band in partitions(ix[k]):
            i = ix[k][band]
            # 误差改善、退步、双门状态变化和新增超米只统计共同作答。
            rows.append(count(both[i], gained[i], lost[i], zchange[i], switched[i],
                              abs(dz[i]) > TOL, abs(dz[i]) > .1, alpha_only[i],
                              delta[i] > TOL, delta[i] < -TOL,
                              both[i] & u["hits"][i] & ~v["hits"][i],
                              both[i] & ~u["hits"][i] & v["hits"][i],
                              (abs(v["e"][i]) <= 1) & (abs(u["e"][i]) > 1)))
        output[k] = rows
    rows = []
    for band in partitions(ix["edge"]):
        i = ix["edge"][band]
        j = i+4
        cu = u["ok"][i] & u["ok"][j]
        cv = v["ok"][i] & v["ok"][j]
        yes = cu & cv
        diff = 1000*(abs(u["e"][j]-u["e"][i])-abs(v["e"][j]-v["e"][i]))
        edge_dz = dz[j]-dz[i]
        rows.append(count(yes, cu & ~cv, cv & ~cu, switched[i] | switched[j],
                          switched[i] & switched[j], yes & (edge_dz != 0),
                          yes & (abs(edge_dz) > TOL), yes & (abs(edge_dz) > .1),
                          diff < -TOL, diff > TOL,
                          yes & (delta[i] >= 0) & (delta[j] >= 0) & (diff > 0),
                          yes & (delta[i] >= -TOL) & (delta[j] >= -TOL) & (diff > TOL),
                          yes & (delta[i] > TOL) & (delta[j] > TOL) & (diff > TOL)))
    output["edge"] = rows
    return output


def pair(left, right, actual):
    bad, gains = [], []
    for k in DETAIL:
        g, c = left[k][0][0], right[k][0][0]
        gain = None if g is None or c is None else c-g
        gains.append(gain)
        if gain is None or gain <= TOL:
            bad.append(k)
    if left["hits"][0] < right["hits"][0]:
        bad.append("hits")
    if left["relief"][0][1]-right["relief"][0][1] > TOL:
        bad.append("relief")
    for k in ("main", "tt"):
        g, c = left[k][0], right[k][0]
        if g[3] or c[3]:
            bad.append(k+".missing")
        if g[0] is None or c[0] is None or g[0]-c[0] > TOL:
            bad.append(k+".mae")
        if g[1]-c[1] > TOL:
            bad.append(k+".cap")
        if g[2] > c[2]:
            bad.append(k+".over")
        if actual[k][0][-1]:
            bad.append(k+".new")
    return dict(gain=gains, failed=bad, actual=actual)


def drift(rows):
    diffs = []
    for i in range(8):
        row = []
        for k in DETAIL:
            a, b = (rows[f"b{i}_keep{x}"][k][0][0] for x in ("A", "B"))
            row.append(abs(a-b) if a is not None and b is not None else None)
        diffs.append(row)
    return diffs, [None if None in col else max(col) for col in zip(*diffs)]


def judge(pairs, limits):
    # 初始层没有重复波动门。训练后每指标分别跨过两个 keep，等价于跨过更低误差者。
    blocks = {}
    opponents = [a for a in END if a != "guard"]
    for i in range(8):
        results = {}
        for arm in opponents:
            record = pairs[f"b{i}_{arm}"]
            ok = [g is not None and h is not None and g > h+TOL
                  for g, h in zip(record["gain"], limits)]
            failures = record["failed"] + [k+".repeat" for k, passed in zip(DETAIL, ok) if not passed]
            record.update(above=ok, failed_all=failures)
            results[arm] = not failures
        results["both_keep"] = results["keepA"] and results["keepB"]
        results["primary"] = results["both_keep"] and results["ncc"]
        blocks[str(i)] = results
    initial = {a: not pairs[a]["failed"] for a in START if a != "guard"}
    initial["primary"] = initial["keep"] and initial["ncc"]
    totals = {k: sum(t[k] for t in blocks.values()) for k in blocks["0"]}
    return dict(initial=initial, blocks=blocks, passed_count=totals, final_primary=totals["primary"] == 8)


def run(lock, polar):
    files = manifest()
    zref, dref, ix, st, totals = population(polar)
    rows, pairs = {}, {}
    for phase in range(-1, 8):
        prefix, arms = ("", START) if phase < 0 else (f"b{phase}_", END)
        group = {}
        for arm in arms:
            key = prefix + arm
            name, sha = files[key]
            z, a = read(lock/name, sha, ("z", "alpha"), crop=True)
            group[arm] = decode(z, a, zref, dref)
            rows[key] = measure(group[arm], ix, st)
        for arm in arms:
            if arm != "guard":
                actual = contact(group["guard"], group[arm], ix)
                pairs[prefix+arm] = pair(rows[prefix+"guard"], rows[prefix+arm], actual)
    check(len(rows) == 80 and len(pairs) == 71, "missing comparison")
    diff, limit = drift(rows)
    gates = judge(pairs, limit)
    return dict(
        study="E080", predictions_sha256=PRED, views=len(files), eps_mm=TOL,
        reference_sha256=REF, old_sha256=OLD, annotations_sha256=list(ANNOTATIONS),
        n=totals, rows=rows, pairs=pairs, keep_abs_mm=diff, drift_mm=limit, gates=gates,
        columns=dict(
            pair="guard versus keyed arm in same phase", gain="opponent minus guard",
            order=["pooled", "480", "672"], six="pooled", gain_and_drift=["fine_mm", "edge_mm"],
            metric=["complete_mm", "cap_mm", "gt1m_answered", "missing", "fail", "conditional_mm"],
            actual_points=["both", "gained", "lost", "different_z", "touched", "dz_gt_eps_mm",
                           "dz_gt_0.1_mm", "alpha_only", "better", "worse", "hit_gained_both",
                           "hit_lost_both", "new_gt1m"],
            actual_edge=["both", "gained", "lost", "either_end_touched", "both_ends_touched",
                         "different_difference", "delta_gt_eps_mm", "delta_gt_0.1_mm", "better",
                         "worse", "reversal_exact", "reversal_eps", "reversal_strict_eps"]))


def selftest():
    check(len(manifest()) == 80, "public manifest")
    poly = [["T", [[0, 0], [3, 3], [0, 3]]], ["P", [[0, 2], [1, 2], [1, 3], [0, 3]]]]
    check(np.array_equal(paint(poly, np.arange(3), np.arange(3)).reshape(3, 3),
                         [[0, 0, 0], [1, 0, 0], [0, 1, 0]]), "half open annotation")
    mask = np.ones((2, 10, 10), bool)
    mask[0, 4, 2] = False
    check(40 in edges(mask) and 6 not in edges(mask), "endpoint and no wrap")
    for name, (dy, dx, r) in STEPS.items():
        l, c, h = offsets(mask, dy, dx, r)
        expected = []
        for b, y, x in np.ndindex(mask.shape):
            cells = [(y+k*dy, x+k*dx) for k in range(-r, r+1)]
            if all(0 <= j < 10 and 0 <= i < 10 and mask[b, j, i] for j, i in cells):
                expected.append(tuple(b*100+j*10+i for j, i in cells[::r]))
        check(list(zip(l, c, h)) == expected, name)
    check(summarize(np.array([np.nan, 1., -1.25, 0.])) ==
          [None, 750., 1, 1, 2, 750.], "missing and strict metre")
    ref = np.full(10, 32.)
    ix = {k: np.arange(10) for k in POINTS}
    ix["edge"] = np.array([0, 1, 2])
    a, b = ref.copy(), ref.copy()
    # 对手两端同偏，主臂两端变准且反向偏，边差恶化。另有超米地址转移。
    b[[0, 4]] += .5
    a[0], a[4] = 32.25, 31.75
    a[2], b[3] = 33.25, 33.25
    alpha = np.ones(10)
    alpha[9] = .125
    u = decode(a, alpha, ref, FB/ref)
    v = decode(b, np.ones(10), ref, FB/ref)
    check(u["hits"].sum() == 9 and v["hits"].sum() == 9, "dual threshold")
    touch = contact(u, v, ix)
    check(touch["edge"][0][-3:] == [1, 1, 1] and touch["fine"][0][-1] == 1
          and touch["tt"][0][7] == 1, "disjoint failures and alpha only")
    st = {"x1": (np.array([0]), np.array([1]), np.array([2]))}
    ix["relief"] = st["x1"][1]
    rec = pair(measure(u, ix, st), measure(v, ix, st), touch)
    check("main.new" in rec["failed"] and "main.over" not in rec["failed"] and
          "tt.new" in rec["failed"] and "edge" in rec["failed"], "paired failure protection")
    alpha[0], alpha[1], alpha[2] = 0, 1.01, np.nan
    broken = decode(a, alpha, ref, FB/ref)
    check(contact(broken, v, ix)["edge"][0][2] == 3 and
          measure(broken, ix, st)["main"][0][0] is None, "alpha and missing endpoints")
    rows = {f"b{i}_keep{arm}": {k: [[float(i if arm == 'A' else 0)]] for k in DETAIL}
            for i in range(8) for arm in "AB"}
    _, limits = drift(rows)
    check(limits == [7., 7.], "all blocks define drift")
    pairs = {a: dict(failed=[]) for a in START if a != "guard"}
    pairs.update({f"b{i}_{a}": dict(failed=[], gain=[8., 8.])
                  for a in END if a != "guard" for i in range(8)})
    pairs["b2_ncc"]["gain"][1] = 7.+TOL
    pairs["b4_keepB"]["gain"][0] = 6.
    pairs["b5_keepA"]["failed"] = ["tt.new"]
    pairs["b0_joint"]["failed"] = ["fine"]
    verdict = judge(pairs, limits)
    check(verdict["initial"]["primary"] and verdict["passed_count"]["primary"] == 5
          and not verdict["final_primary"], "strict drift and primary opponents")
    print("public manifest and artificial cases passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", action="store_true")
    p.add_argument("--lock", type=Path)
    p.add_argument("--polar", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.test:
        if args.lock or args.polar or args.save:
            p.error("use --test alone")
        selftest()
        return
    if args.lock is None or args.polar is None:
        p.error("both --lock and --polar are required")
    out = HERE / "peer.json"
    if args.save and out.exists():
        p.error("refusing to replace peer.json")
    report = run(args.lock, args.polar)
    raw = (json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()
    if args.save:
        with out.open("xb") as f:
            f.write(raw)
    else:
        check(out.read_bytes() == raw, "report not reproduced")
    print("views", report["views"], "pairs", len(report["pairs"]), "sha256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
