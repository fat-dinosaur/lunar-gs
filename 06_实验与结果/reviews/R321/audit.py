"""R321 只读 T11 已锁定阵列，按站内并集独立复算。启动时用 -B，禁写上游目录。"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from bounds import limits, switch_limits

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / "records"
R278 = HERE.parent / "R278"
ROOT = HERE.parents[2]
TOPS = (80, 272, 464, 656, 848, 1040)
CODES = "NGDX"
CELLS = [i + j for i in CODES for j in CODES if i + j != "XX"]


def need(ok, info):
    if not ok:
        raise ValueError(info)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, sha):
    with path.open("rb") as file:
        need(hashlib.file_digest(file, "sha256").hexdigest() == sha, "散列不符 " + path.name)
    return path


def verify_locks(run):
    specs = load(REC / "E060/manifest.json")["inputs"]
    e59 = REC / "E059/predictions.json"
    e42, e44 = REC / "E042/scores.json", REC / "E044/predictions.json"
    for f in (e59, e42, e44, R278 / "terrain278.py", R278 / "reader1.json", R278 / "reader2.json"):
        verify(f, specs[f.relative_to(ROOT).as_posix()])
    verify(run / e59.name, specs[e59.relative_to(ROOT).as_posix()])
    lock = load(e59)
    need(lock["settings"] == load(run / "settings.json"), "E059 参数不符")
    need(tuple(lock["settings"]["tops"]) == TOPS, "行带不符")
    src = load(e44)["views"]
    refs = load(e42)
    for s in "ABC":
        meta = lock["stations"][s]
        need(meta == load(run / (s + ".json")) and meta["fb"] > 0, "站配置")
        for top in TOPS:
            name = f"{s}_{top}.npz"
            verify(run / name, meta["files"][name])
    return lock, src, refs


def strip(x):
    need(x.shape == (1216, 1936), "图幅")
    return np.concatenate([x[y + 16:y + 80, 400:1904].ravel() for y in TOPS])


def read_station(s, run, polar, locks):
    from terrain278 import masks
    lock, src, refs = locks
    fb = lock["stations"][s]["fb"]
    layers = {k: [] for k in ("d0", "d1", "p0", "p1", "M", "w0", "w1")}
    for top in TOPS:
        with np.load(run / f"{s}_{top}.npz", allow_pickle=False) as packet:
            for key, arr in layers.items():
                v = packet[key]
                need(v.shape == (64, 1936), "锁定预测图幅")
                arr.append(v[:, 400:1904].ravel())
    f = {k: np.concatenate(v).astype(float) for k, v in layers.items()}
    raw_z = []
    for j, lamp in enumerate(("30", "270")):
        name = f"{s}_{lamp}"
        path = verify(polar / "run/predictions" / (name + ".npz"), src[name]["sgbm_sha256"])
        with np.load(path, allow_pickle=False) as packet:
            d = f[f"d{j}"]
            p = f[f"p{j}"]
            need(np.array_equal(d, strip(packet["disparity_px"]), equal_nan=True), "原解不符")
            active = np.isfinite(d)
            need((d[active] >= 64).all(), "低于锁定搜索下限")
            need(np.array_equal(np.isfinite(p), active), "PC 支持不符")
            need((np.abs(p[active] - d[active]) < .8000001).all(), "PC 步长")
            raw_z.append(strip(packet["depth_m"]).astype(float))
    path = verify(polar / "eval" / (s + ".npz"), refs[s]["reference_sha256"])
    with np.load(path, allow_pickle=False) as packet:
        q = strip(packet["q"]).astype(bool)
        dt = strip(packet["disparity_px"]).astype(float)
        zt = strip(packet["depth_m"]).astype(float)
    need((np.isfinite(zt[q]) & np.isfinite(dt[q])).all(), "参考缺失")
    regions = masks(s)
    areas = {key: q & strip(regions[key]) for key in ("lower", "upper", "band", "other")}
    areas["full"] = q
    return f, raw_z, dt, zt, areas, fb


def decisions(f):
    a, b = f["d0"], f["d1"]
    p, q = f["p0"], f["p1"]
    both = np.isfinite(a) & np.isfinite(b)
    any_ok = np.isfinite(a) | np.isfinite(b)
    h = np.fmax(p, q)
    l = np.fmin(p, q)
    gap = h - l
    chosen = np.where(f["w0"] >= f["w1"], p, q)
    expected = np.where(both & (gap <= 1), .5 * (p + q), chosen)
    need(np.array_equal(f["M"], expected, equal_nan=True), "M 重建")
    need(np.array_equal(np.isfinite(f["M"]), any_ok), "M 覆盖")
    low = np.fmin(a, b)
    gates = {"N0": both, "N4": both & (gap > 4),
             "edge": both & (low >= 64) & (low <= 65) & (np.fmax(a, b) - low > 4)}
    # 只有双可用。用原定义逐点检查，防止把 64–65 的另一侧忽略掉。
    edge = ((a >= 64) & (a <= 65)) | ((b >= 64) & (b <= 65))
    need(np.array_equal(gates["edge"], edge & (abs(a - b) > 4)), "边缘定义")
    for k in ("N4", "edge"):
        need((gap[gates[k]] > 1).all(), "门内不应使用均值")
    out = {"M": f["M"], "N0": np.fmax(a, b)}
    for key in ("N4", "edge"):
        out[key] = np.where(gates[key], h, f["M"])
    return gates, out


def errors(f, raw_z, zt, fb, out):
    def residual(d):
        # 按原规则，恰好等于原解时保留归档轴深，保护边界。
        z = fb / d
        for i in range(2):
            m = d == f[f"d{i}"]
            z[m] = raw_z[i][m]
        return z - zt

    e = {k: residual(d) for k, d in out.items()}
    for j in (0, 1):
        e[f"d{j}"] = raw_z[j] - zt
        e[f"p{j}"] = residual(f[f"p{j}"])
    return e


def count(x):
    return int(np.count_nonzero(x))


def mean_mm(vector):
    return float(vector.mean() * 1000) if vector.size else None


def classes(e, t):
    return np.where(~np.isfinite(e), 3, np.where(e < -t, 0, np.where(e > t, 2, 1)))


def table(a, b, t):
    code = classes(a, t) * 4 + classes(b, t)
    n = np.bincount(code, minlength=16)
    need(n[-1] == 0, "双缺失不在评价域")
    return dict(zip(CELLS, map(int, n[:-1]), strict=True))

def direction(s, area, roi, f, out, e, gates):
    a, b = (np.isfinite(f[k]) for k in ("d0", "d1"))
    use = roi & (a | b)
    base = dict(station=s, area=area, q=count(roi), n=count(use),
                both=count(use & a & b), only30=count(use & ~b), only270=count(use & ~a))
    m = e["M"][use]
    for key, gate in gates.items():
        on = gate & use
        stem = "d" if key == "N0" else "p"
        # N0 含单解，其余两种方法只在双解入门域改变方向。
        pool = use if key == "N0" else on
        x, y = e[stem + "0"][pool], e[stem + "1"][pool]
        near, far = np.fmin(x, y), np.fmax(x, y)
        paired = np.isfinite(x) & np.isfinite(y)
        actual = e[key][pool]
        need(np.array_equal(near, actual), "较大视差与较小轴深不同")
        need(count(paired) == count(on), "双解分母")
        chosen = e[key][use]
        changed = use & (out[key] != out["M"])
        if key != "N0":
            need(not (changed & ~on).any(), "门外改动")
            need(np.array_equal(e["M"][pool][changed[pool]], far[changed[pool]]), "换解前非远")
        common = dict(base, method=key, gate=count(on), M_near=count(on & (out[key] == out["M"])),
                      changed=count(changed), M_mae_mm=mean_mm(abs(m)), mae_mm=mean_mm(abs(chosen)),
                      random_gain_m=float((abs(far) - abs(near)).sum() * .5))
        for t in (1., .1):
            cells = table(x, y, t)
            P = cells["DG"] + cells["GD"]
            H = cells["NG"] + cells["GN"]
            need(P - H == count(abs(far) > t) - count(abs(near) > t), "超限改变量")
            need(count(near < -t) == sum(c for k, c in cells.items() if "N" in k), "左尾")
            need(count(near > t) == sum(cells[k] for k in ("DD", "DX", "XD")), "右尾")
            bad, orig = abs(chosen) > t, abs(m) > t
            fixed, new = count(~bad & orig), count(bad & ~orig)
            if key != "N0":
                sw = table(x[changed[pool]], y[changed[pool]], t)
                need(fixed == sw["GD"] + sw["DG"] and new == sw["GN"] + sw["NG"], "相对 M 换解")
            loss = (abs(far) - abs(near)) * .5
            yield dict(common, t_mm=round(t*1000), M_bad=count(orig), bad=count(bad),
                       fixed=fixed, new=new, DD_gain_m=float(loss[near > t].sum()),
                       NN_gain_m=float(loss[far < -t].sum()), **cells)


def original_fine(s, area, roi, f, out, e, dt):
    for j, lamp in enumerate(("30", "270")):
        key = f"d{j}"
        use = roi & np.isfinite(f[key])
        fine = use & (abs(e[key]) <= 1.) & (abs(f[key] - dt) <= 1.)
        pc = abs(e[f"p{j}"][fine])
        m = abs(e["M"][fine])
        for name, disp in out.items():
            ae = abs(e[name][fine])
            good = (ae <= 1) & (abs(disp[fine] - dt[fine]) <= 1)
            row = dict(pair=f"{s}_{lamp}", area=area, method=name, n=count(use),
                       gross=count(abs(e[name][use]) > 1.), n_f=count(fine),
                       pc_mm=mean_mm(pc), mae_f_mm=mean_mm(ae),
                       fine_lost=count(~good), fine_bad=count(ae > 1),
                       fixed_vs_M=count((m > 1) & (ae <= 1)), new_vs_M=count((m <= 1) & (ae > 1)))
            # 各误差档对该对原细层 MAE 相比 PC 的贡献，均使用原细层总分母。
            for label, group in (("small", ae <= .1), ("mid", (ae > .1) & (ae <= 1)), ("severe", ae > 1)):
                row[label + "_delta"] = float((ae[group] - pc[group]).sum() * 1000 / len(ae))
            yield row


def derive(row):
    # 只由列联计数重算锐界。另存于一张短表，便于单独解释符号。
    z = {k: int(row[k]) for k in CELLS}
    def margins(j, include_single):
        return tuple(sum(v for cell, v in z.items() if cell[j] == i and (include_single or "X" not in cell))
                     for i in "NGD")

    a, b = margins(0, False), margins(1, False)
    both = sum(a)
    r = sum(z[k] for k in ("DD", "NN", "ND", "DN"))
    need(both == sum(b) == int(row["gate"]), "门内数")
    P, H = z["GD"] + z["DG"], z["GN"] + z["NG"]
    result = {k: row[k] for k in ("station", "area", "method", "t_mm")}
    result.update(gate=both, P=P, H=H, O=z["DN"]+z["ND"], double_bad=r,
                  gain=(P-H)/2, gain_vs_M=int(row["fixed"])-int(row["new"]))
    for missing, key in [(True, "all"), (False, "paired")]:
        for fixed in (False, True):
            lo, hi = limits(margins(0, missing), margins(1, missing), both, r if fixed else None)
            need(lo <= P-H <= hi, "锐界外")
            label = key + ("_r" if fixed else "")
            result[label + "_min"] = lo / 2
            result[label + "_max"] = hi / 2
    if both:
        g = ((a[2] - a[0])*b[1] + (b[2] - b[0])*a[1]) / (2 * both)
        r_ind = (both - a[1]) * (both - b[1]) / both
    else:
        g = r_ind = None
    low = high = None
    if row["method"] != "N0":
        low, high = switch_limits(both, P, H, int(row["changed"]))
        need(low <= result["gain_vs_M"] <= high, "相对 M 的界错")
    return dict(result, ind_gain=g, ind_double_bad=r_ind, switch_low=low, switch_high=high)


def edge_guard(s, f, z, zt, areas, fb, gates, out, e):
    tol = .001
    bound = fb / 65.8000001 - 1 - tol
    margin = []
    for j in (0, 1):
        d = f[f"d{j}"]
        valid = areas["full"] & np.isfinite(d)
        margin.append(float(np.max(abs(z[j][valid] - fb/d[valid]))))
    need(max(margin) <= tol, "归档换算超过 1 mm")
    far = np.fmax(e["p0"], e["p1"])
    for area in ("lower", "full", "other", "band"):
        roi = areas[area]
        gate = gates["edge"] & roi
        change = gate & (out["edge"] != out["M"])
        safe = zt < bound
        need((far[gate & safe] > 1).all(), "受保护远解未超米")
        need((far[change] == e["M"][change]).all(), "换解原值不同")
        yield dict(station=s, area=area, fb_m_px=fb, B_m=bound, archive_max_mm=max(margin)*1000,
                   q=count(roi), q_safe=count(roi & safe), gate=count(gate),
                   gate_safe=count(gate & safe), gate_far_deep=count(gate & (far > 1)),
                   changed=count(change), changed_safe=count(change & safe),
                   worsened=count(change & (abs(e["edge"]) > abs(e["M"]))),
                   worsened_safe=count(change & safe & (abs(e["edge"]) > abs(e["M"]))))


def pooled(rows):
    # 仅汇总加性量。跨站重新计算的边际界允许站间交换，与各站界之和分开。
    keys = ("area", "method", "t_mm")
    out = {}
    for row in rows:
        k = tuple(row[key] for key in keys)
        if k not in out:
            out[k] = dict(station="ABC", **dict(zip(keys, k, strict=True)))
        group = out[k]
        for a in (*CELLS, "gate", "fixed", "new", "changed"):
            group[a] = group.get(a, 0) + row[a]
    return list(out.values())


def write(path, records):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(v, 9) if type(v) is float else v for k, v in row.items()})


def main(run, polar, dest):
    need(not dest.exists(), "请指定未占用的输出目录")
    locks = verify_locks(run)
    sys.path.insert(0, str(R278))
    obs, fine, quartiles, guards = [], [], [], []
    for s in "ABC":
        f, z, dt, zt, areas, fb = read_station(s, run, polar, locks)
        gates, out = decisions(f)
        e = errors(f, z, zt, fb, out)
        guards.extend(edge_guard(s, f, z, zt, areas, fb, gates, out, e))
        paired = areas["lower"] & gates["N0"]
        score = np.minimum(f["w0"], f["w1"])
        q1 = float(np.quantile(score[paired], .25, method="linear"))
        areas["weak"] = paired & (score <= q1)
        areas["rest"] = paired & (score > q1)
        need(np.array_equal(paired, areas["weak"] | areas["rest"]), "分层漏项")
        quartiles.append(dict(station=s, threshold=q1, paired=count(paired), weak=count(areas["weak"]),
                              no_window=count(paired & (score < 0)), zero=count(paired & (score == 0))))
        for name, area in areas.items():
            obs.extend(direction(s, name, area, f, out, e, gates))
            if name in ("lower", "upper", "full"):
                fine.extend(original_fine(s, name, area, f, out, e, dt))
        print(s, len(obs), len(fine), flush=True)
        del f, z, dt, zt, areas, gates, e, out
    stats = [derive(v) for v in obs + pooled(obs)]
    dest.mkdir(parents=True)
    for name, rows in (("observed", obs), ("bounds", stats), ("fine", fine), ("quartiles", quartiles),
                       ("guard", guards)):
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("audit.py E059_RUN POLAR 新输出目录")
    main(*map(Path, sys.argv[1:]))
