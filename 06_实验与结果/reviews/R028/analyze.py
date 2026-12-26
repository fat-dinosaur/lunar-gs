"""R028 无参考读出。只读获准预测及已锁定 Git 回执，写入仅限首次。"""
import argparse
import csv
from datetime import datetime
import io
import math
from pathlib import Path

import numpy as np
from scipy.special import j1, jn_zeros

from disk import XY, check, disk
from sealed import HERE, OTHERS, TRACKS, cases, sha

LAYERS = ("nominal40", "guard40")
SCALES = ("center", "d30", "d40", "d50", "g40")


def per_site(site, maps, estimates, other):
    mask = maps["common"]
    p, b = estimates["gs"], estimates[other]
    diff = np.where(mask, maps["gs"]-maps[other], np.nan)
    grid = diff[mask]
    u = dict(key=site["key"], date=site["date"], row=site["row"], other=other,
             nominal40=1, guard40=site["guard40"], same_scales=site["same_scales"])
    u.update(grid_mad_m=float(np.mean(abs(grid))), grid_rms_m=float(np.sqrt(np.mean(grid**2))),
             grid_max_m=float(abs(grid).max()), nodes40_mad_m=float(np.mean(abs(diff[disk().inside]))))
    for name in SCALES:
        k = name+"_m"
        # 仅在同址资格上比较尺度，所有 d 采用原始回执相减，便于逐位接续。
        u[k] = None if name in ("d30", "d50") and not site["same_scales"] else p[k]-b[k]
    for d in (30, 40, 50):
        k = f"d{d}_m"
        if u[k] is not None:
            check(abs(disk(d).signed(diff)-u[k]) <= 1.e-8, k+" 差场交叉核验")
    signed, lower, absolute, upper = disk().absolute(diff)
    check(abs(signed-u["d40_m"]) <= 1.e-8, "有符号差")
    check(abs(signed) <= lower+1e-10 and lower <= absolute+1e-10 <= upper+2e-10, "相消界")
    cap = abs(u["d40_m"])
    u.update(p1_signed_m=signed, lo_m=lower, mean_abs_m=absolute, hi_m=upper,
             positive_m=(absolute+signed)/2, negative_m=(absolute-signed)/2,
             cap_m=cap, cancel_m=absolute-abs(signed),
             cancel_ratio=1-abs(signed)/absolute if absolute > 0 else None,
             phase_1m=min(cap, 1.))
    return u


def linked(a, b):
    if a["date"] != b["date"] or int(b["row"])-int(a["row"]) != 1:
        return False
    gap = (datetime.fromisoformat(b["utc"])-datetime.fromisoformat(a["utc"])).total_seconds()
    x, y, u, v = [math.radians(float(p[k])) for p in (a, b) for k in ("lon_E", "lat_N")]
    chord = math.sin((v-y)/2)**2+math.cos(y)*math.cos(v)*math.sin((u-x)/2)**2
    distance = 3474800*math.asin(math.sqrt(chord))
    return .9 <= gap <= 1.1 and 1350 <= distance <= 1650


def mean(v):
    return math.fsum(v)/len(v)


def by_pass(rows, dates, fn):
    blocks = [[fn(r) for r in rows if r["date"] == d] for d in dates]
    return mean([mean(v) for v in blocks]) if all(blocks) else None


def populations():
    for d in TRACKS:
        yield d, (d,)
    yield "equal3", tuple(TRACKS)


def summarize(sites, contrasts):
    for layer in LAYERS:
        for label, dates in populations():
            roster = [s for s in sites if s["date"] in dates]
            for other in OTHERS:
                sub = [r for r in contrasts if r[layer] and r["date"] in dates and r["other"] == other]
                out = dict(layer=layer, population=label, other=other, registered=len(roster), n=len(sub))
                for name in ("grid_mad_m", "grid_rms_m", "nodes40_mad_m", "lo_m", "mean_abs_m",
                             "hi_m", "d40_m", "cap_m", "phase_1m"):
                    out[name] = by_pass(sub, dates, lambda r: r[name])
                ratio = out["mean_abs_m"]
                out["cancel_ratio"] = 1-out["cap_m"]/ratio if ratio else None
                out["abs_signed_mean_m"] = abs(out["d40_m"]) if out["d40_m"] is not None else None
                out["largest_m"] = max((r["cap_m"] for r in sub), default=None)
                lookup = {r["key"]: r["cap_m"] for r in sub}
                out["all_cap_m"] = by_pass(roster, dates, lambda s: lookup.get(s["key"], 0.))
                out["any_subset_cap_m"] = (mean([max(r["cap_m"] for r in sub if r["date"] == d)
                                                  for d in dates]) if out["cap_m"] is not None else None)
                yield out


def scales(contrasts):
    for layer in ("same_scales", "guard40"):
        for label, dates in populations():
            for other in OTHERS:
                sub = [r for r in contrasts if r[layer] and r["date"] in dates and r["other"] == other]
                out = dict(layer=layer, population=label, other=other, n=len(sub))
                for name in SCALES:
                    out[name+"_cap_m"] = by_pass(sub, dates, lambda r: abs(r[name+"_m"]))
                yield out


def adjacent(sites, pos, contrasts):
    edges = []
    for a, b in zip(sites, sites[1:]):
        if linked(pos[a["key"]], pos[b["key"]]):
            edges.append((a, b))
    lookup = {(c["key"], c["other"]): c["d40_m"] for c in contrasts}
    for layer in LAYERS:
        for label, dates in [*populations(), ("candidate2", tuple(TRACKS)[1:])]:
            pairs = [(a, b) for a, b in edges if a["date"] in dates]
            for other in OTHERS:
                seq = [dict(date=a["date"], delta=lookup[b["key"], other]-lookup[a["key"], other])
                       for a, b in pairs if a[layer] and b[layer]]
                yield dict(layer=layer, population=label, other=other, geometry=len(pairs), n=len(seq),
                           cap_m=by_pass(seq, dates, lambda r: abs(r["delta"])),
                           signed_m=by_pass(seq, dates, lambda r: r["delta"]))


def transfer():
    d = disk()
    zero = float(jn_zeros(1, 1)[0])
    for period in sorted([4, 6, 8, 10, 12, 16, 20, 24, 32, 40*math.pi/zero, 40, 60, 80, 160]):
        k = 2*math.pi/period
        x = k*d.radius
        out = dict(period_m=period, disk_ideal=float(2*j1(x)/x))
        for name, axis in (("east", [1, 0]), ("se", [1, 1]), ("ne", [1, -1])):
            phase = (XY@axis)*k/np.linalg.norm(axis)
            check(abs(d.kernel@np.sin(phase)) < 1.e-12, "非中心对称")
            out["p1_"+name] = float(d.kernel@np.cos(phase))
        yield out


def write_outputs(tables, create):
    for name, rows in tables.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            check(row.keys() == rows[0].keys(), "列不一致")
            check(all(not isinstance(x, float) or math.isfinite(x) for x in row.values()), "非有限结果")
            w.writerow(row)
        data = buf.getvalue().encode()
        path = HERE/name
        if create and not path.exists():
            with path.open("xb") as fp:
                fp.write(data)
        check(path.read_bytes().replace(b"\r\n", b"\n") == data, "复算差异 "+name)
        print(name, len(rows), sha(data))


def compute(root):
    sites, pos, contrasts = [], {}, []
    for s, p, a, estimates in cases(root):
        sites.append(s)
        pos[s["key"]] = p
        if s["nominal40"]:
            contrasts.extend(per_site(s, a, estimates, m) for m in OTHERS)
    check(len(sites) == 154 and sum(s["array_count"] for s in sites) == 4544, "未覆盖全批")
    check([sum(s[k] for s in sites) for k in LAYERS] == [135, 131], "与预审分母不符")
    for layer in (*LAYERS, "same_scales"):
        for r in contrasts:
            n = sum(s["date"] == r["date"] and s[layer] for s in sites)
            r["w_"+layer] = 1/(3*n) if r[layer] else 0.
    print("D40 triangles, nonzero weights, 1/sum(w^2):",
          len(disk().idx), len(disk().nodes), 1/(disk().kernel@disk().kernel))
    print("largest D40 delta vs signed receipt:", max(abs(r["p1_signed_m"]-r["d40_m"]) for r in contrasts))
    return {"sites.csv": sites, "contrasts.csv": contrasts,
            "summary.csv": list(summarize(sites, contrasts)),
            "scales.csv": list(scales(contrasts)), "edges.csv": list(adjacent(sites, pos, contrasts)),
            "transfer.csv": list(transfer())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="主仓根，只读约定的 out/NNN 文件")
    parser.add_argument("--write", action="store_true", help="仅首次生成，已有表格只核对")
    args = parser.parse_args()
    write_outputs(compute(args.root.resolve(strict=True)), args.write)
