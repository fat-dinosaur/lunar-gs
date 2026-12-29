"""R328 逐块表和分组表互检，仅读取两份 CSV。"""
import argparse
import csv
from itertools import product
from math import hypot, inf, isfinite
from pathlib import Path

CELL = "station eye i j level dx dy repeat passed ix iy".split()
KEY = "station eye level group".split()
INTS = "total n over1".split()
FLOATS = "dx50 dx95 dy50 dy95 r50 r95 ax95 ay95 lo50 hi50 lo95 hi95".split()
LEVELS = ("low", "mid", "strong")
GROUPS = ("integer", "calc", "R", "X")
PAIRS = tuple(product("ABC", ("left", "right")))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path, needed):
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        table = csv.DictReader(src, strict=True)
        header = table.fieldnames or []
        require(set(needed) <= set(header) and len(header) == len(set(header)),
                f"{path} 列缺失或重复 {header}")
        for d in table:
            require(None not in d and None not in d.values(),
                    f"{path} 第 {table.line_num} 行列数不一致")
            yield d


def point(d, names, key):
    a, b = (d[k] for k in names)
    if a == b == "":
        return None
    require(a != "" and b != "", f"{key} 的 {names} 只缺一轴")
    xy = float(a), float(b)
    require(all(isfinite(x) for x in xy), f"{key} 非有限位移")
    return xy


def read_cells(path):
    missing = {(*p, i, j) for p in PAIRS for i in range(18) for j in range(23)}
    data = {p: [] for p in PAIRS}
    for d in rows(path, CELL):
        p = d["station"], d["eye"]
        key = (*p, int(d["i"]), int(d["j"]))
        require(key in missing, f"重复或越界 {key}")
        missing.remove(key)
        require(d["level"] in LEVELS, f"{key} 纹理层未知")
        flags = d["repeat"], d["passed"]
        require(flags in (("0", "0"), ("1", "0"), ("1", "1")), f"{key} 门次序错误")
        raw = point(d, ("ix", "iy"), key)
        xy = point(d, ("dx", "dy"), key)
        require(raw is None or all(abs(x) <= 6 and (2*x).is_integer() for x in raw),
                f"{key} 整峰半差越界或非半像素倍数")
        require(xy is None or raw is not None, f"{key} 内插缺整数解")
        require(flags[0] == "0" or xy is not None, f"{key} 重复门缺内插解")
        selected = (raw, xy, xy if flags[0] == "1" else None,
                    xy if flags[1] == "1" else None)
        data[p].append((d["level"], selected))
    require(not missing, f"有 {len(missing)} 个计划块缺失")
    return data


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    i, rem = divmod((len(ordered)-1)*p, 100)
    if rem == 0:
        return ordered[i]
    return ((100-rem)*ordered[i] + rem*ordered[i+1])/100


def stats(total, xy):
    n = len(xy)
    require(n <= total, "分母小于入选数")
    x = [a for a, _ in xy]
    y = [b for _, b in xy]
    r = [hypot(a, b) for a, b in xy]
    out = dict(total=total, n=n, over1=sum(v > 1 for v in r))
    for p in (50, 95):
        for label, values in (("dx", x), ("dy", y), ("r", r),
                              ("lo", r+[0]*(total-n)), ("hi", r+[inf]*(total-n))):
            out[label+str(p)] = quantile(values, p)
    out["ax95"] = quantile(list(map(abs, x)), 95)
    out["ay95"] = quantile(list(map(abs, y)), 95)
    return out


def matches(text, v):
    if v is None:
        return text == ""
    if v == inf:
        return text == "inf"
    if type(v) is int:
        return int(text) == v
    return abs(float(text) - v) <= 1e-9


def verify(cells, summary):
    data = read_cells(cells)
    keys = {(*p, level, g) for p in PAIRS for level in ("all", *LEVELS) for g in GROUPS}
    for d in rows(summary, KEY+INTS+FLOATS):
        key = tuple(d[k] for k in KEY)
        require(key in keys, f"重复或未定义的汇总键 {key}")
        keys.remove(key)
        station, eye, level, group = key
        sample = [pts[GROUPS.index(group)] for lev, pts in data[station, eye]
                  if level == "all" or lev == level]
        expected = stats(len(sample), [x for x in sample if x is not None])
        for name, v in expected.items():
            try:
                ok = matches(d[name], v)
            except ValueError:
                ok = False
            require(ok, f"{key} {name} 应为 {v!r}，表内为 {d[name]!r}")
    require(not keys, f"缺少汇总键 {sorted(keys)}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", nargs="?", type=Path, default=root/"cells.csv")
    parser.add_argument("summary", nargs="?", type=Path, default=root/"summary.csv")
    args = parser.parse_args()
    verify(args.cells, args.summary)
    print("R328 核对通过，2484 个块键、96 个切片、每片 3 项计数和 12 项分位。")
