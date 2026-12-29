"""R306 ADD30 独立复算。只取双确认、双强、双细同址横向 4 px 边。

python -I -B strong4.py POLAR E059_RUN
只读六份校正输入、E042 参考与单灯原预测、E059 原封盘和 R278 标签。
默认复核 strong4.csv，首次制表加 --write。二阶矩为非中心矩，单位 mm²。

临界值复核。初版用 np.sum 累加平方，A 站 55,205 中心、45,823 边。
与 R296 原门逐点对照，A 站各灯有 2 个左眼方差恰等于 16 的窗因舍入
异侧。第二、第三条带的共同中心数各加一、减一，边数各加一、减二。
主表按 63e62b35 的 einsum 求和及除法次序，A 站 45,822 边。另算 np.sum
仅核验临界敏感性，B、C 未变。相同中心数并不保证相同地址。
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tally import LABELS, LIGHTS, TOP, WIDTH, locked_files, original, require, strips, verified
sys.path.pop(0)

TONE = np.rint(255*np.sqrt(np.arange(4096, dtype=float)/4095.))
FIELDS = ("station", "method", "n", "mse30_mm2", "mse270_mm2", "cross_mm2")


def photo(path, digest):
    with np.load(verified(path, digest), allow_pickle=False) as a:
        fields = tuple(a[k] for k in ("left", "right", "valid_left", "valid_right"))
    require(all(x.shape == (1216, 1936) for x in fields), "照片尺寸")
    require(all(x.dtype == np.uint16 and x.max() <= 4095 for x in fields[:2]), "读数范围")
    require(all(x.dtype == bool for x in fields[2:]), "有效性")
    return tuple(np.lib.stride_tricks.sliding_window_view(x, (9, 9)) for x in fields)


def pass_eye(raw, gray):
    # R296 main 双眼均采用 9×9 总体标准差、9×8 横向差的均方根。
    t = gray.reshape(-1, 81)
    c = t-t.mean(axis=1, keepdims=True)
    grad = np.diff(gray, axis=2).reshape(-1, 72)
    var = np.einsum("ij,ij->i", c, c)/81.
    gx2 = np.einsum("ij,ij->i", grad, grad)/72.
    good = (raw.mean(axis=(1, 2)) > 64.) & (np.count_nonzero(raw >= 4090., axis=(1, 2)) < 5)
    rule = good & (var >= 16.) & (gx2 >= 4.)
    ss = np.sum(c*c, axis=1)
    alt = good & (ss >= 81*16.) & (np.sum(grad*grad, axis=1) >= 72*4.)
    return rule, c, var, alt, ss


def gate(lamp, x, y, dr, audit=None):
    """按 Q 的参考视差定位。整列只核真实权重非零的像元。"""
    left, right, vl, vr = lamp
    rx = x-dr
    h, w = left.shape[:2]
    valid = ((x >= 4) & (x <= w+3) & (y >= 4) & (y <= h+3) &
             np.isfinite(rx) & (rx >= 4) & (rx <= w+3))
    alt = valid.copy()
    take = np.flatnonzero(valid)
    for start in range(0, len(take), 1024):
        ix = take[start:start+1024]
        a, b = y[ix]-4, x[ix]-4
        lo, hi = np.floor(rx[ix]).astype(int)-4, np.ceil(rx[ix]).astype(int)-4
        blend = (rx[ix]-(lo+4))[:, None, None]
        ok = (vl[a, b] & vr[a, lo] & vr[a, hi]).all(axis=(1, 2))
        l, r0, r1 = left[a, b], right[a, lo], right[a, hi]
        u, v = r0.astype(float), r1.astype(float)
        ol, cl, vl0, al, sl = pass_eye(l, TONE[l])
        op, cp, vp0, ap, sp = pass_eye(u + blend*(v-u), TONE[r0] + blend*(TONE[r1]-TONE[r0]))
        den = np.sqrt(vl0*vp0)
        top = np.einsum("ij,ij->i", cl, cp)/81.
        rho = np.divide(top, den, out=np.full_like(top, -2.), where=den > 0.)
        valid[ix] = ok & ol & op & (rho >= .60)
        alt[ix] = ok & al & ap & (np.sum(cl*cp, axis=1) >= .60*np.sqrt(sl*sp))
        change = valid[ix] != alt[ix]
        if change.any():
            # 左眼灰度为整数，用 81ΣI²−(ΣI)² 判定方差是否确实等于 16。
            t = TONE[l[change]].reshape(-1, 81).astype(np.int64)
            require(np.all(81*(t*t).sum(1)-t.sum(1)**2 == 16*81**2)
                    and np.all(ol[change] != al[change]), "非方差临界差异")
    if audit is not None:
        audit.append(alt)
    return valid


def check_gate():
    # 最右列无效，整像素窗不触及它，前移半像素才触及。
    image = np.tile(np.arange(12, dtype=np.uint16)*150+180, (9, 1))
    vl = np.ones_like(image, dtype=bool)
    vr = vl.copy()
    vr[:, -1] = False
    lamp = tuple(np.lib.stride_tricks.sliding_window_view(x, (9, 9)) for x in (image, image, vl, vr))
    require(gate(lamp, np.array([7, 7]), np.array([4, 4]), np.array([1., .5])).tolist()
            == [True, False], "整数支撑")
    full = np.full((2, 9, 9), 400., dtype=float)
    full[:, 0, :4] = 4090.
    full[1, 0, 4] = 4090.
    require(pass_eye(full, TONE[full.astype(int)])[0].tolist() == [True, False], "饱和上限")


def station_rows(station, polar, run, qinfo, sinfo, config):
    sys.path.insert(0, str(LABELS))
    import terrain278
    sys.path.pop(0)
    ta, tb = (strips(m) == terrain278.T for m in terrain278.labels(station))
    path = polar / "eval" / (station + ".npz")
    with np.load(verified(path, qinfo[station]["reference_sha256"]), allow_pickle=False) as ref:
        valid = strips(ref["q"]) & ta & tb
        dr = strips(ref["disparity_px"]).astype(float)
        zr = strips(ref["depth_m"]).astype(float)
    raws, lamps = [], []
    cfg = config[station]
    for label in LIGHTS:
        key = station + "_" + label
        name = key+".npz"
        d, z = original(polar / "run/predictions" / name, sinfo[key]["sgbm_sha256"])
        valid &= np.isfinite(d) & (np.abs(d-dr) <= 1.) & (np.abs(z-zr) <= 1.)
        raws.append((d, z))
        lamps.append(photo(polar / "run/inputs" / name, sinfo[key]["input_sha256"]))
    totals = {"raw": [], "pc": []}
    centers = n = alt_n = alt_centers = 0
    changed = [0, 0]
    for band, top in enumerate(TOP):
        points = np.flatnonzero(valid[band])
        row, col = np.divmod(points, WIDTH)
        use = np.ones(len(points), dtype=bool)
        audit = []
        for k, lamp in enumerate(lamps):
            accepted = gate(lamp, col+400, row+top+16, dr[band, points], audit)
            changed[k] += int(np.count_nonzero(accepted != audit[k]))
            use &= accepted
        alternate = np.zeros((64, WIDTH), dtype=bool)
        alternate.ravel()[points[audit[0] & audit[1]]] = True
        alt_centers += int(alternate.sum())
        alt_n += int(np.count_nonzero(alternate[:, :-4] & alternate[:, 4:]))
        centers += int(use.sum())
        eligible = np.zeros_like(valid[band])
        eligible[points[use]] = True
        start = points[use & (col < WIDTH-4)]
        i = start[eligible[start+4]]
        j = i+4
        n += len(i)
        f = f"{station}_{top}.npz"
        residuals = {"raw": [], "pc": []}
        with np.load(verified(run / f, cfg["files"][f]), allow_pickle=False) as archive:
            for light, (d, z) in enumerate(raws):
                raw = archive[f"d{light}"][:, 400:1904].ravel()
                require(np.array_equal(raw, d[band], equal_nan=True), "单灯起点")
                pc = archive[f"p{light}"][:, 400:1904].ravel()
                require(np.all(np.isfinite(pc[eligible]) & (pc[eligible] > 0)), "PC 空洞")
                for method, pred in (("raw", raw), ("pc", pc)):
                    def zhat(idx):
                        u = pred[idx]
                        out = cfg["fb"]/u
                        for ds, zs in raws:
                            out = np.where(u == ds[band, idx], zs[band, idx], out)
                        return out
                    edge = (zhat(j)-zhat(i)) - (zr[band, j]-zr[band, i])
                    residuals[method].append(edge*1000.)
        for method, (a, b) in residuals.items():
            totals[method].append((math.fsum(a*a), math.fsum(b*b), math.fsum(a*b),
                                   .5*math.fsum((a-b)**2)))
    require(n > 0, "无有效边")
    print(station, "双强双细双确认中心", centers, "x4 边", n)
    print(station, "np.sum 敏感性中心、边及两灯单点分歧", alt_centers, alt_n, changed)
    for method, values in totals.items():
        l, r, cross, diff = [math.fsum(col)/n for col in zip(*values, strict=True)]
        require(abs((l+r)*.5-diff-cross) <= 1.e-8, "互差恒等式")
        yield station, method, n, l, r, cross


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("polar", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    check_gate()
    q, s, pred, _ = locked_files()
    rows = [v for st in "ABC" for v in station_rows(st, args.polar, args.run, q, s, pred)]
    require(len(rows) == 6, "站与方法")
    path = HERE / "strong4.csv"
    if args.write:
        with path.open("x", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([FIELDS, *rows])
    with path.open(newline="", encoding="utf-8") as f:
        table = csv.reader(f)
        require(tuple(next(table)) == FIELDS, "列")
        for a, b in zip(rows, table, strict=True):
            require([str(v) for v in a[:3]] == b[:3], "身份与计数")
            require(all(abs(x-float(y)) <= 1.e-8 for x, y in zip(a[3:], b[3:], strict=True)), "矩")
    print("六行二阶矩核验通过。")


if __name__ == "__main__":
    main()
