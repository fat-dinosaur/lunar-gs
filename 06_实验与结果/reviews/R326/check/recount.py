"""R326 主域复算。仅复用 R306 的封盘读取、强门、标签和旧矩。

python -B -I recount.py R306_CHECK POLAR E059_RUN [--write]
R306_CHECK 是 00967a83 对应仓库的 06_实验与结果/reviews/R306/check，
POLAR 含 eval 与 run，E059_RUN 含十八包。首次写表加 --write，不覆盖旧表。
ALL 按边合并。station 切点的 ALL 是各站各切再并，故没有单一切点。
"""
import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

OLD = {
    "strong4.py": "49d906724f2c1610b66d0db47f6707a93b393e8ea0b0ab4fd7fd27a6534c3b6e",
    "tally.py": "21fd55d645498139c50ccf42f348e37fe28b4a0b5abc7ee2ea0753dcddf3895a",
    "strong4.csv": "9b86adc53317c728a5a494ee8ac40dc12edd0f35119cedfc21c3abf41d9e657f",
}
HEADER = ("station", "scheme", "group", "method", "n", "q25_mm", "q50_mm", "q75_mm",
          "mae30_mm", "mae270_mm", "mse30_mm2", "mse270_mm2", "cross_mm2", "diff_mm2")
METHODS = ("raw", "pc")
EMPTY = ("", "", "")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def lock(path):
    for name, expected in OLD.items():
        data = (path / name).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == expected, name)
    sys.path.insert(0, str(path.resolve()))
    import strong4
    import tally
    sys.path.pop(0)
    strong4.check_gate()
    with (path / "strong4.csv").open(encoding="utf-8", newline="") as f:
        old = {(r["station"], r["method"]): r for r in csv.DictReader(f)}
    return strong4, tally, tally.locked_files()[:3], old


def slope_groups(abs_c):
    cuts = np.quantile(abs_c[np.isfinite(abs_c)], [0.25, 0.5, 0.75], method="linear")
    label = np.searchsorted(cuts, abs_c, side="left") + 1
    label[~np.isfinite(abs_c)] = 0
    return tuple(cuts), label


def third_point(mask, q, z):
    y, x = np.nonzero(mask[:, :-4] & mask[:, 4:])
    state = np.full(len(y), "outside", dtype="<U7")
    inside = x >= 4
    state[inside] = "noQ"
    ids = np.flatnonzero(inside)
    valid = ids[q[y[ids], x[ids] - 4]]
    state[valid] = "third"
    c = np.full(len(y), np.nan)
    r, k = y[valid], x[valid]
    c[valid] = np.abs((z[r, k-4] - 2*z[r, k]) + z[r, k+4]) * 1000.
    check(np.all(np.isfinite(c[valid])), "第三点有限性")
    return y, x, c, state


def test():
    # 横向不得跨行。第 4 列起边的第三点有 Q 但未过强门，第 5 列起边缺第三点。
    mask = np.zeros((2, 13), bool)
    mask[0, [2, 4, 5, 6, 8, 9, 12]] = True
    mask[1, 3] = True
    q = mask.copy()
    q[0, 0] = True
    z = np.ones(mask.shape)
    z[0, 0] = 1.25
    _, x, c, state = third_point(mask, q, z)
    check(list(x) == [2, 4, 5, 8] and list(state) == ["outside", "third", "noQ", "third"]
          and c[1] == 250. and c[3] == 0., "第三点只需在列域且有 Q")
    cuts, ids = slope_groups(np.array([0., 1., 1., 1., 2., np.nan]))
    check(cuts == (1., 1., 1.) and list(ids) == [1, 1, 1, 1, 4, 0], "并列切点")


def read_station(st, polar, run, strong, t, locked):
    refs, single, params = locked
    cfg = params[st]
    sys.path.insert(0, str(t.LABELS))
    import terrain278
    sys.path.pop(0)

    def grid(a):
        return t.strips(a).reshape(len(t.TOP), t.HEIGHT, t.WIDTH)

    with np.load(t.verified(polar / "eval" / f"{st}.npz", refs[st]["reference_sha256"]),
                 allow_pickle=False) as ref:
        q = grid(ref["q"]).astype(bool)
        z = grid(ref["depth_m"]).astype(np.float64)
        d = grid(ref["disparity_px"]).astype(np.float64)
    check(np.isfinite(z[q]).all() and np.isfinite(d[q]).all(), "Q 非有限")
    valid = q.copy()
    for labels in terrain278.labels(st):
        valid &= grid(labels) == terrain278.T
    original = []
    for key in (st+"_30", st+"_270"):
        path = polar / "run/predictions" / (key+".npz")
        ds, zs = (a.reshape(q.shape) for a in t.original(path, single[key]["sgbm_sha256"]))
        original.append((ds, zs))
        valid &= (np.abs(ds-d) <= 1) & (np.abs(zs-z) <= 1)
    for key in (st+"_30", st+"_270"):
        photo = strong.photo(polar / "run/inputs" / (key+".npz"), single[key]["input_sha256"])
        for b, top in enumerate(t.TOP):
            r, k = np.nonzero(valid[b])
            valid[b, r, k] = strong.gate(photo, k+400, r+top+16, d[b, r, k])
        del photo
    chunks = []
    for b, top in enumerate(t.TOP):
        y, x, c, state = third_point(valid[b], q[b], z[b])
        delta = z[b, y, x+4] - z[b, y, x]
        e = np.empty((2, 2, len(x)), dtype=float)
        name = f"{st}_{top}.npz"
        with np.load(t.verified(run / name, cfg["files"][name]), allow_pickle=False) as pack:
            for light in range(2):
                for im, tag in enumerate(("d", "p")):
                    field = pack[tag+str(light)][:, 400:1904]
                    if im == 0:
                        check(np.array_equal(field, original[light][0][b], equal_nan=True), "原视差")
                    rows = y[:, None]
                    cols = np.column_stack((x, x+4))
                    disp = field[rows, cols]
                    check((np.isfinite(disp) & (disp > 0)).all(), "预测无效")
                    pred = cfg["fb"] / disp
                    for ds, zs in original:
                        pred = np.where(disp == ds[b, rows, cols], zs[b, rows, cols], pred)
                    e[im, light] = (pred[:, 1] - pred[:, 0] - delta)*1000.
        check(np.isfinite(e).all(), "预测非有限")
        chunks.append((c, state, e))
    return tuple(np.concatenate(parts, axis=-1) for parts in zip(*chunks, strict=True))


def moments(e):
    a, b = e
    if not len(a):
        return ("",)*6
    v = [math.fsum(t)/len(a) for t in (abs(a), abs(b), a*a, b*b, a*b, (a-b)**2/2)]
    check(abs((v[2]+v[3])/2 - v[4] - v[5]) < 1.e-8, "MSE 分解")
    return tuple(v)


def verify_original(data, old):
    for st, (c, state, e) in data.items():
        for im, method in enumerate(METHODS):
            row = old[st, method]
            check(len(c) == int(row["n"]), "旧分母")
            ref = [float(row[k]) for k in HEADER[10:13]]
            check(np.allclose(moments(e[im])[2:5], ref, rtol=0, atol=1.e-8), "旧矩")
    check(sum(len(row[0]) for row in data.values()) == 67781, "全边数")


def report(data):
    c, state, e = (np.concatenate(v, axis=-1) for v in zip(*data.values(), strict=True))
    names = np.concatenate([np.full(len(part[0]), st) for st, part in data.items()])
    cut, pooled = slope_groups(c)
    local = np.zeros_like(pooled)
    per = {"ALL": EMPTY}
    for st in data:
        per[st], local[names == st] = slope_groups(c[names == st])
    for st in (*data, "ALL"):
        use = np.ones(len(c), bool) if st == "ALL" else names == st
        bins = [("base", "all", use, EMPTY), ("base", "third", use & (state == "third"), EMPTY),
                ("base", "missing", use & (state != "third"), EMPTY),
                ("base", "outside", use & (state == "outside"), EMPTY),
                ("base", "noQ", use & (state == "noQ"), EMPTY)]
        for scheme, labels, cuts in (("pooled", pooled, cut), ("station", local, per[st])):
            check(np.array_equal(labels > 0, state == "third"), "主域")
            bins.extend((scheme, str(i), use & (labels == i), cuts) for i in range(1, 5))
        for scheme, group, where, cuts in bins:
            for im, method in enumerate(METHODS):
                yield (st, scheme, group, method, int(where.sum()), *cuts, *moments(e[im][:, where]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("check306", "polar", "run"):
        p.add_argument(name, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    test()
    strong, t, locked, old = lock(args.check306)
    data = {st: read_station(st, args.polar, args.run, strong, t, locked) for st in "ABC"}
    verify_original(data, old)
    rows = list(report(data))
    path = Path(__file__).with_name("recount.csv")
    if args.write:
        with path.open("x", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([HEADER, *rows])
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        check(tuple(next(reader)) == HEADER, "表头")
        for row, ref in zip(rows, reader, strict=True):
            check(list(map(str, row[:5])) == ref[:5], "身份与分母")
            for a, b in zip(row[5:], ref[5:], strict=True):
                check(b == "" if a == "" else math.isclose(a, float(b), abs_tol=1.e-8,
                                                           rel_tol=1.e-10), "分组矩")
    print("R306 旧矩与 R326 表复算通过，汇总行数", len(rows))


if __name__ == "__main__":
    main()
