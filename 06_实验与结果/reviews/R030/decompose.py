"""E008 同帧差分无参考分解。只拼接已冻结方法，所有表都保留登记方向和原权重。"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import io
import math
from pathlib import Path

from aperture import clearance, integral, point_value
from pairs import CONTROLS, GS, METHODS, dual_lower, mass, overview, require, rows
from public_api import ORBITS, encode, sha
from signed_maps import HERE, map_bytes, public

EPS = 1.e-8  # 只用于数值复核和划分诊断计数，不改变任何边、权重、积分或汇总。


def available(root, receipts, beams):
    groups = defaultdict(list)
    for b in beams:
        groups[b.site].append(b)
    amplitudes = {k: {} for k in CONTROLS}
    arrays = checked = valid = rounded = 0
    err = dict(clearance=0., point=0., signed_disc=0., amplitude_roundoff=0.)
    for key, obj in receipts.items():
        group = groups[obj["binding"]["position"]["site"]]
        maps = map_bytes(root, key, obj)
        arrays += len(maps)
        if not maps:
            require(all(b.disc is b.point is None for b in group), "失败地图仍有读出")
            continue
        mask = maps["common"]
        for b, s in zip(group, obj["spots"], strict=True):
            q = s["common"]["clearance_m"]
            require((q is None) == (not mask.any()), "空域净空")
            if q is not None:
                err["clearance"] = max(err["clearance"], abs(clearance(mask, b.es)-q))
        for k in CONTROLS:
            j = METHODS.index(k)
            field = maps["gs"].astype(float)-maps[k].astype(float)
            for b in group:
                checked += 1
                part = integral(field, mask, b.es)
                require((part is None) == (b.disc is None), "盘资格 "+b.key)
                if part is None:
                    continue
                valid += 1
                t, d = b.point[GS]-b.point[j], b.disc[GS]-b.disc[j]
                err["point"] = max(err["point"], abs(point_value(field, b.es)-t))
                err["signed_disc"] = max(err["signed_disc"], abs(part.signed-d))
                err["amplitude_roundoff"] = max(err["amplitude_roundoff"], abs(d)-part.amplitude)
                rounded += int(abs(d) > part.amplitude)
                a = max(abs(d), part.amplitude)
                require(part.lower-EPS <= a <= part.upper+EPS and dual_lower(b.es, t, d) <= a+EPS,
                        "端点幅度界 "+b.key)
                amplitudes[k][b.key] = a
    require(max(err.values()) <= EPS, "地图与公开回执不一致")
    expected = {b.key for b in beams if b.disc is not None}
    require(all(set(d) == expected for d in amplitudes.values()), "端点资格不同")
    audit = dict(local_pairs=len(receipts), verified_arrays=arrays, tested_discs=checked,
                 valid_discs=valid, roundoff_adjustments=rounded, max_error_m=err)
    return amplitudes, audit


def support(records, beams, receipts):
    status = {r["binding"]["position"]["site"]: r["result"]["status"] for r in receipts.values()}
    categories = defaultdict(list)
    for r in records:
        state = status[r["site"]]
        if r["active"]:
            key = "available"
        elif state != "ok":
            key = state
        else:
            key = "support_both" if r["reason_a"] and r["reason_b"] else "support_one"
        categories[key].append(r)
    cuts = {}
    for k, g in sorted(categories.items()):
        weight = sum(map(mass, g), Fraction())
        cuts[k] = dict(edges=len(g), weight=str(weight), value=float(weight))
    active = [r for r in records if r["active"]]
    return dict(status=Counter(status.values()), sites=len(status), sites_with_edge=len({r["site"] for r in active}),
                frames=len({(r["orbit"], r["frame"]) for r in records}),
                frames_with_edge=len({(r["orbit"], r["frame"]) for r in active}),
                beams=len(beams), beams_with_disc=sum(b.disc is not None for b in beams),
                edge_partition=cuts)


def checks(records, by_key, control):
    """同一端点参照同时取 gs、对照及中间值，直接计算两种损失并验双端等号。"""
    j = METHODS.index(control)
    sharp = order = identity = 0.
    counts = Counter()
    for r in records:
        if not r["active"]:
            continue
        x, y = (by_key[r[k]].disc for k in ("a", "b"))
        for s in (0., .25, .5, .75, 1.):
            u, v = ((1-s)*p[j]+s*p[GS] for p in (x, y))
            diff = abs((y[j]-x[j])-(v-u))-abs((y[GS]-x[GS])-(v-u))
            sharp = max(sharp, abs(diff-(2*s-1)*r["D"]))
        order = max(order, abs(r["signed"]-r["signed_edge_order"]))
        identity = max(identity, abs(r["A"]-r["D"]-r["disc_loss"]-r["move_loss"]))
        require(r["A"]+EPS >= r["C"] >= r["D"]-EPS, "两级不等式")
        counts["nonconstant"] += r["D"] > EPS
        counts["disc"] += r["disc_loss"] > EPS
        counts["disc_by_lower"] += r["A_lower"]-r["C"] > EPS
        counts["move"] += r["move_loss"] > EPS
        counts["disc_larger"] += r["disc_loss"]-r["move_loss"] > EPS
        counts["move_larger"] += r["move_loss"]-r["disc_loss"] > EPS
        counts["disc_gt_point"] += r["D"]-r["D_point"] > EPS
        counts["point_gt_disc"] += r["D_point"]-r["D"] > EPS
        dp = r["t_b"]-r["t_a"]
        counts["opposite"] += min(abs(dp), r["D"]) > EPS and dp*r["signed"] < 0
    require(max(sharp, order, identity) <= EPS, "尖锐性或分解残差")
    return dict(max_sharp_error_m=sharp, max_order_error_m=order,
                max_split_error_m=identity, counts=dict(counts))


def endpoint_table(beams, base, amps):
    degrees, active = Counter(), Counter()
    for r in base:
        pair = (r["a"], r["b"])
        degrees.update(pair)
        if r["active"]:
            active.update(pair)
    for b in beams:
        out = dict(key=b.key, orbit=b.orbit, site=b.site, frame=b.frame, spot=b.spot,
                   disc_ok=b.disc is not None, reason=b.reason, degree=degrees[b.key],
                   active_degree=active[b.key])
        for k in CONTROLS:
            a = d = t = c = lower = None
            if b.disc is not None:
                j = METHODS.index(k)
                a = amps[k][b.key]
                d = b.disc[GS]-b.disc[j]
                t = b.point[GS]-b.point[j]
                c, lower = abs(d), dual_lower(b.es, t, d)
            out.update({k+"_"+z: v for z, v in zip(("A", "d", "C", "t", "lower"), (a, d, c, t, lower))})
        yield out


def edge_table(records):
    keys = ("orbit", "site", "frame", "a", "b", "spot_a", "spot_b", "bin15", "inv_weight",
            "active", "reason_a", "reason_b")
    for i, group in enumerate(zip(*records.values(), strict=True), 1):
        out = dict(id=f"same_{i:04d}", **{k: group[0][k] for k in keys})
        for r in group:
            require(all(out[k] == r[k] for k in keys), "不共同的边")
            for k in ("A", "C", "D", "signed", "disc_loss", "move_loss", "D_point", "A_lower"):
                out[r["control"]+"_"+k] = r[k]
        yield out


def totals_table(records):
    for k, rs in records.items():
        totals = overview(rs, ORBITS)
        for orbit, obj in [("all", totals), *totals["by_orbit"].items()]:
            common = {j: obj[j] for j in ("n", "usable", "planned_mass", "active_mass", "coverage", "full_cap_m")}
            for graph in ("planned_graph", "active_graph"):
                common.update({graph+"_"+name: value for name, value in obj[graph].items()})
            for mode in ("fixed", "conditional", "equal_orbit_conditional"):
                if mode not in obj:
                    continue
                measures = obj[mode] if obj[mode] is not None else dict.fromkeys(obj["fixed"])
                yield dict(control=k, orbit=orbit, mode=mode, **common, **measures)


def table(items):
    first, *rest = items
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
    out.writeheader()
    out.writerows([first, *rest])
    return f.getvalue().encode()


def assemble(root):
    receipts, beams, edges, report = public()
    raw = {k: rows(beams, edges, k) for k in CONTROLS}
    report.update(support=support(raw["inverse"], beams, receipts))
    if root is None:
        print(encode(report).decode())
        print(table(totals_table(raw)).decode(), end="")
        return {}
    amps, report["map_checks"] = available(root, receipts, beams)
    records = {k: rows(beams, edges, k, amps[k]) for k in CONTROLS}
    by_key = {b.key: b for b in beams}
    report.update(controls={}, tolerance_m=EPS)
    for k, rs in records.items():
        for r, q in zip(rs, raw[k], strict=True):
            require(all(r[col] == q[col] for col in q if col not in ("A", "A_a", "A_b", "disc_loss")),
                    "公开回执独立量变化")
        report["controls"][k] = checks(rs, by_key, k)
    out = {"edges.csv": table(edge_table(records)),
           "endpoints.csv": table(endpoint_table(beams, records["inverse"], amps)),
           "totals.csv": table(totals_table(records))}
    report["sha256"] = {k: sha(v) for k, v in out.items()}
    out["audit.json"] = encode(report)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--public-only", action="store_true", help="仅由 Git 公开回执复算，打印结果")
    where.add_argument("--root", type=Path, help="已授权项目根，仅读固定站号的回执与地图")
    parser.add_argument("--save", action="store_true", help="首次独占创建结果，默认逐字节检查已有表")
    opt = parser.parse_args()
    require(not (opt.save and opt.public_only), "公开模式仅打印")
    out = assemble(opt.root.resolve(strict=True) if opt.root else None)
    if opt.save:
        require(all(not (HERE/name).exists() for name in out), "不覆盖已有结果")
    for name, data in out.items():
        if opt.save:
            with (HERE/name).open("xb") as f:
                f.write(data)
        require((HERE/name).read_bytes() == data, "复算差异 "+name)
        print(name, len(data), sha(data))


if __name__ == "__main__":
    main()
