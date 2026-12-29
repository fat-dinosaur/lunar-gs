"""R306 双确认单灯原细层复算。逐带扁平地址法，不调用 E059 评分。

python -I -B tally.py POLAR E059_RUN
POLAR 含 eval 与 run/predictions，E059_RUN 含 A_80.npz 等十八包。
默认验证 check.csv。首次制表才加 --write，已有文件拒绝覆盖。
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parents[2]
REC = EX / "records"
LABELS = EX / "reviews/R278"
TOP = tuple(range(80, 1041, 192))
LIGHTS = ("30", "270")
HEIGHT, WIDTH = 64, 1504
NAMES = ("area", "pair", "method", "axis", "n", "mae_mm", "hit", "hit_sum_mm")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verified(path, digest):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, path.name)
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locked_files():
    manifest = read_json(REC / "E059/manifest.json")
    q, s, pred = REC / "E042/scores.json", REC / "E044/predictions.json", REC / "E059/predictions.json"
    for p in (q, s, pred, LABELS / "terrain278.py", LABELS / "reader1.json", LABELS / "reader2.json"):
        verified(p, manifest["inputs"][p.relative_to(EX.parent).as_posix()])
    lock = read_json(pred)
    require(tuple(lock["settings"]["tops"]) == TOP, "条带起点")
    return read_json(q), read_json(s)["views"], lock["stations"], manifest["outputs"]["trials.csv"]


def strips(image):
    require(image.shape == (1216, 1936), "输入大小")
    return np.stack([image[t+16:t+80, 400:1904].ravel() for t in TOP])


def original(path, sha):
    with np.load(verified(path, sha), allow_pickle=False) as a:
        return tuple(strips(a[name]).astype(np.float64) for name in ("disparity_px", "depth_m"))


def addresses(valid):
    """每个数组只含 64×1504 一个带。正向平移时逐个检查轴边界。"""
    ii = np.flatnonzero(valid)
    yield "point", ii, None
    for tag, pos, size, stride in (("x", ii % WIDTH, WIDTH, 1), ("y", ii // WIDTH, HEIGHT, WIDTH)):
        for step in (4, 16):
            a = ii[pos < size-step]
            b = a + step*stride
            keep = valid[b]
            yield tag+str(step), a[keep], b[keep]


def selfcheck():
    loc = np.zeros((HEIGHT, WIDTH), bool)
    # 同一行跨过中间空洞，跨行错接，纵向最后一条合法边。
    loc[0, [0, 16, WIDTH-2]] = True
    loc[1, 2] = True
    loc[[-1, -5], 17] = True
    counts = {name: len(i) for name, i, j in addresses(loc.ravel())}
    require(counts == dict(point=6, x4=0, x16=1, y4=1, y16=0), "地址自测")
    # 端点残差都超米且同号，一条边，误差仅 125 mm。
    require(metric(np.array([-1.25, -1.125]), np.array([0]), np.array([1]))
            == (1, 125., 1, 125.), "超米定义")


def metric(error, i, j):
    start = error[i]
    hit = np.abs(start) > 1.
    if j is None:
        loss = np.abs(start)
    else:
        end = error[j]
        hit |= np.abs(end) > 1.
        loss = np.abs(end-start)
    return len(loss), float(loss.sum()) * 1000., int(hit.sum()), math.fsum(loss[hit]) * 1000.


def confirm_tail(error, axis, result):
    """另从每个超米点反查前后邻点。双端超米边按无向边去重。"""
    grid = error.reshape(HEIGHT, WIDTH)
    large = np.argwhere(np.abs(grid) > 1.)
    if axis == "point":
        losses = [abs(grid[y, x]) for y, x in large]
    else:
        dy, dx = (0, int(axis[1:])) if axis[0] == "x" else (int(axis[1:]), 0)
        edges = set()
        for y, x in large:
            for sign in (-1, 1):
                v, u = y+sign*dy, x+sign*dx
                if 0 <= v < HEIGHT and 0 <= u < WIDTH and math.isfinite(grid[v, u]):
                    edges.add(tuple(sorted(((y, x), (v, u)))))
        losses = [abs(grid[b]-grid[a]) for a, b in edges]
    require(len(losses) == result[2], "反查超米数量")
    require(math.isclose(math.fsum(losses)*1000., result[3], rel_tol=1.e-10,
                         abs_tol=1.e-7), "反查超米损失")


def station_parts(polar, run, station, qinfo, sinfo, config):
    sys.path.insert(0, str(LABELS))
    import terrain278
    sys.path.pop(0)
    # 只用冻结的两位读图者标签，各自为 T 才入组。
    ta, tb = (strips(m) == terrain278.T for m in terrain278.labels(station))
    path = polar / "eval" / (station + ".npz")
    with np.load(verified(path, qinfo[station]["reference_sha256"]), allow_pickle=False) as ref:
        usable = strips(ref["q"]).astype(bool) & ta & tb
        dt = strips(ref["disparity_px"]).astype(np.float64)
        zt = strips(ref["depth_m"]).astype(np.float64)
    require(np.isfinite(dt[usable]).all() and np.isfinite(zt[usable]).all(), "参考")
    keys = [station + "_" + light for light in LIGHTS]
    raw = [original(polar / "run/predictions" / (k+".npz"), sinfo[k]["sgbm_sha256"]) for k in keys]
    cfg = config[station]
    require(cfg["station"] == station and cfg["fb"] > 0, "站号与标定")
    for band, top in enumerate(TOP):
        name = f"{station}_{top}.npz"
        with np.load(verified(run / name, cfg["files"][name]), allow_pickle=False) as pack:
            values = {k: pack[k][:, 400:1904].ravel().astype(np.float64)
                      for k in ("d0", "d1", "p0", "p1", "M", "H")}
        for k, (d, z) in enumerate(raw):
            require(np.array_equal(values[f"d{k}"], d[band], equal_nan=True), "原视差与封盘")
        for k, (d, z) in enumerate(raw):
            selected = (usable[band] & np.isfinite(d[band]) &
                        (np.abs(dt[band]-d[band]) <= 1.) & (np.abs(zt[band]-z[band]) <= 1.))
            support = list(addresses(selected))
            for method, field in (("raw", f"d{k}"), ("pc", f"p{k}"), ("M", "M"), ("H", "H")):
                disp = values[field]
                require(np.all(np.isfinite(disp[selected]) & (disp[selected] > 0)), "预测缺失")
                pred = np.full_like(disp, np.nan)
                np.divide(cfg["fb"], disp, out=pred, where=selected)
                # 先 30 再 270，同视差时严格保留 E042 轴深和原来的阈值边界。
                for d0, z0 in raw:
                    use = selected & (disp == d0[band])
                    pred[use] = z0[band, use]
                error = pred - zt[band]
                require(np.isfinite(error[selected]).all(), "非有限轴深")
                for axis, i, j in support:
                    result = metric(error, i, j)
                    confirm_tail(error, axis, result)
                    yield (keys[k], method, axis), result


def calculate(polar, run, q, s, pred):
    partial = defaultdict(list)
    for station in "ABC":
        for key, values in station_parts(polar, run, station, q, s, pred):
            partial[key].append(values)
    require(len(partial) == 120, "120 项")
    out = []
    for (pair, method, axis), rows in partial.items():
        require(len(rows) == len(TOP), "六带")
        counts, sums, hits, tail = zip(*rows, strict=True)
        n = sum(counts)
        require(n > 0, "空分母")
        out.append(dict(area="lower", pair=pair, method=method, axis=axis, n=n,
                        mae_mm=math.fsum(sums)/n, hit=sum(hits), hit_sum_mm=math.fsum(tail)))
    return out


def compare(rows, digest):
    # 先完成全部数组统计，再开 E059 逐项表。触边与触边损失和在该表中没有对应列。
    path = verified(REC / "E059/trials.csv", digest)
    with path.open(encoding="utf-8", newline="") as f:
        old = {(r["pair"], r["method"]): r for r in csv.DictReader(f) if r["area"] == "lower"}
    diff = []
    for row in rows:
        ref = old[row["pair"], row["method"]]
        axis = row["axis"]
        if axis == "point":
            require(row["hit"] == int(ref["fine_bad"]), "转超米")
            nn, mm = "n_f", "mae_f_mm"
        else:
            nn, mm = axis+"_n", axis+"_mm"
        require(row["n"] == int(ref[nn]), "分母")
        diff.append(abs(row["mae_mm"]-float(ref[mm])))
    require(max(diff) <= 1.e-8, "均值")
    print(f"E059 核对 {len(rows)} 个分母、24 个转超米计数相符，MAE 最大差 {max(diff):.4g} mm。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polar", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    selfcheck()
    q, s, pred, digest = locked_files()
    rows = calculate(args.polar, args.run, q, s, pred)
    compare(rows, digest)
    table = HERE / "check.csv"
    if args.write:
        with table.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, NAMES, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with table.open(encoding="utf-8", newline="") as f:
        for a, b in zip(rows, csv.DictReader(f), strict=True):
            for k in ("pair", "method", "axis", "n", "area", "hit"):
                require(str(a[k]) == b[k], k)
            require(abs(a["mae_mm"] - float(b["mae_mm"])) <= 1.e-8, "mae_mm")
            require(math.isclose(a["hit_sum_mm"], float(b["hit_sum_mm"]), rel_tol=1.e-10,
                                 abs_tol=1.e-7), "hit_sum_mm")
    print("120 行独立复算与 check.csv 相符。")


if __name__ == "__main__":
    main()
