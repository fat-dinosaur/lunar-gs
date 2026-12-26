"""在 R033 锁定的两组见证和零位上做直接积分。程序没有位移、方向或筛边参数。"""
import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

from enclosure import I, U, disc
from locked import HERE, ORBITS, Q, encode, get_inputs, keyhash, require, sha, subsets, vectors, weight
from signed_maps import map_bytes
from pairs import METHODS
from aperture import EAST, SOUTH, TOL, integral

METHOD = ("inverse", "gs")
MODES = ("zero", "raw_0", "raw_1", "disk_0", "disk_1")


def as_interval(q):
    n, d = q.numerator*U, q.denominator
    return I(n//d, -(-n//d))


def center(b, shift):
    binary, text = shift
    base = tuple(map(Q, b.es))
    exact = tuple(x+y for x, y in zip(base, binary))
    # 三种向量解释和两种盘心解释，外加双精度加法末位。
    rounded = tuple(Q(float(y)) for y in binary)
    applied = tuple(x+float(y) for x, y in zip(b.es, binary))
    bound = Q()
    for x, y, z, v, p, t in zip(base, binary, text, rounded, applied, exact):
        bound += abs(x-Q(str(float(x))))+max(abs(y-z), abs(y-v))+abs(Q(p)-t)
    require(bound < Q(1, 10**8), "中心差异超出余量")
    return exact, applied, bound


def endpoint(fields, mask, b, shift, log):
    exact, xy, delta = center(b, shift)
    certified = disc(fields, mask, exact)
    reads = []
    for field, method, (val, span) in zip(fields, METHOD, certified):
        direct = integral(field, mask, xy)
        require(direct is not None, "见证盘不完整")
        z = direct.signed
        # 仅两盘不重合部分有效。单侧面积至多 2*pi*R*delta。
        expand = as_interval(span*delta*4/5).hi
        band = I(val.lo-expand, val.hi+expand)
        gap = max(abs(Q(z)-Q(band.lo, U)), abs(Q(z)-Q(band.hi, U)))
        require(gap < Q(1, 10**8), "解析与区间积分不合")
        log["max_float_vs_interval_m"] = max(log["max_float_vs_interval_m"], float(gap))
        log["max_read_width_m"] = max(log["max_read_width_m"], (band.hi-band.lo)/U)
        log["max_integer_width_m"] = max(log["max_integer_width_m"], (val.hi-val.lo)/U)
        if shift[0] == (0, 0):
            err = abs(b.disc[METHODS.index(method)]-z)
            require(err <= 1e-8, "零位端点")
            log["max_receipt_zero_m"] = max(log["max_receipt_zero_m"], err)
        reads.append((z, band))
    log["distinct_endpoint_shifts"] += 1
    return reads


def box_check(obj, maps, log):
    if not maps:
        require(not any(p["box_full"] for s in obj["spots"] for p in s["pressure"].values()),
                "空地图有完整框")
        return
    bad = ~maps["common"]
    x, y = EAST[bad], SOUTH[bad]
    for s in obj["spots"]:
        u, v = s["es_m"]
        for rad, p in s["pressure"].items():
            d = int(rad)
            edge = 96-max(abs(u), abs(v))-d
            dx, dy = abs(x-u)-d-1.5, abs(y-v)-d-1.5
            rect = np.maximum(dx, dy).min(initial=edge)
            rounded = np.hypot(np.maximum(dx, 0.), np.maximum(dy, 0.)).min(initial=edge)
            require(not p["box_full"] or (rounded > 2.5+TOL and p["circle_full"]), "框内完整性")
            log["rect_disagreements"][rad] += int(bool(rect > 2.5+TOL) != p["box_full"])
            if not p["box_full"] and p["nodes_full"] == (2*d/.75+1)**2:
                log["nodes_full_box_rejected"][rad] += 1


def integrate(root, receipts, beams, cases, specs):
    obs = {}
    log = dict(max_float_vs_interval_m=0., max_read_width_m=0., max_integer_width_m=0.,
               max_receipt_zero_m=0., distinct_endpoint_shifts=0, arrays=0, map_pairs=0,
               rect_disagreements={"3": 0, "6": 0}, nodes_full_box_rejected={"3": 0, "6": 0})
    needed = {r: {p for e in cases[r, "all"][0] for p in (e.a, e.b)} for r in ("3", "6")}
    for k, obj in receipts.items():
        maps = map_bytes(root, k, obj)
        require(not maps or all(maps[n].dtype.itemsize <= 8 for n in METHOD), "高度精度")
        box_check(obj, maps, log)
        log["arrays"] += len(maps)
        log["map_pairs"] += 1
        for s in obj["spots"]:
            key = s["key"]
            b = beams[key]
            cache = {}
            for r in needed:
                if key not in needed[r]:
                    continue
                for mode in MODES:
                    vector = specs[r, str(b.orbit), mode]
                    if vector not in cache:
                        cache[vector] = endpoint([maps[n] for n in METHOD], maps["common"], b, vector, log)
                    obs[key, r, mode] = cache[vector]
        if int(k) % 50 == 0:
            print("stations", k, "endpoint shifts", log["distinct_endpoint_shifts"], flush=True)
    return obs, log


def measure(obs, values, r, use, mode):
    pieces = []
    total = I(0)
    for e in use:
        ref = Q(values[e.b]-values[e.a], 1000)
        pred_a, pred_b = obs[e.a, r, mode], obs[e.b, r, mode]
        loss = [abs(y[0]-x[0]-float(ref)) for x, y in zip(pred_a, pred_b)]
        limits = [abs(y[1]-x[1]-as_interval(ref)) for x, y in zip(pred_a, pred_b)]
        pieces.append((loss[0]-loss[1])/e.inv_weight)
        total = total+(limits[0]-limits[1])/e.inv_weight
    return math.fsum(pieces), total


def outward(n, up):
    # 定向舍入至 14 位小数，写出的十进制本身即为闭包端点。
    f = 10**14
    t = -(-n*f//U) if up else n*f//U
    return ("-" if t < 0 else "")+f"{abs(t)//f}.{abs(t)%f:014d}"


def bounds(band):
    return outward(band.lo, False), outward(band.hi, True)


def summarize(obs, cases, values, shifts):
    flags = {(s["radius_m"], s["orbit"], s["index"]) for s in shifts if s["shrink"]}
    table = []
    for (r, track), (use, p) in cases.items():
        mass = sum(map(weight, use), Q())
        for mode in MODES:
            orig = mode.startswith("raw")
            zero = mode == "zero"
            j = None if zero else int(mode[-1])
            flagged = sum(a == r and (track == "all" or track == b) and c == j for a, b, c in flags)
            nominal = float(p["nominal_m"])
            old = float(p["table_zero_m"] if zero else p["table_witness_m"][j])
            direct, band = measure(obs, values, r, use, mode)
            lo, hi = bounds(band)
            c_lo, c_hi = bounds(band*mass.denominator/mass.numerator)
            err = max(abs(Q(direct)-Q(band.lo, U)), abs(Q(direct)-Q(band.hi, U)))
            require(err < Q(1, 10**8), "原权累计误差过大")
            if zero:
                require(abs(direct-nominal) < 1e-8, "零位与原支持不符")
            if orig:
                require(abs(direct-old)+float(err) <= float(p["source_error_m"])+1e-10,
                        "直接见证超出 SP01 误差范围")
            sign = "positive" if Q(lo) > 0 else "negative" if Q(hi) < 0 else "unknown"
            table.append(dict(radius_m=r, orbit=track, mode=mode, n=len(use), mass=str(mass),
                              support_sha256=keyhash(use), flagged=flagged, admissible=not (orig and flagged),
                              direct_m=direct, lower_m=lo, upper_m=hi, sign=sign,
                              conditional_m=direct/float(mass), cond_lower_m=c_lo, cond_upper_m=c_hi,
                              float_gap_m=float(err), sp01_table_m=old if zero or orig else None,
                              direct_minus_table_m=direct-old if zero or orig else None,
                              nominal_gap_m=direct-nominal if zero else None))
    return table


def checks(table):
    result = {}
    require(len(table) == 90, "结果缺行")
    for r in ("3", "6"):
        data = {(t["orbit"], t["mode"]): t for t in table if t["radius_m"] == r}
        for mode in MODES:
            group = [data[str(o), mode] for o in ORBITS]
            total = data["all", mode]
            require(sum(Q(t["mass"]) for t in group) == Q(total["mass"]) and
                    sum(t["n"] for t in group) == total["n"] and
                    abs(math.fsum(t["direct_m"] for t in group)-total["direct_m"]) < 1e-14,
                    "分轨合计不符")
            require(sum(Q(t["lower_m"]) for t in group) <= Q(total["upper_m"]) and
                    sum(Q(t["upper_m"]) for t in group) >= Q(total["lower_m"]), "总量与分轨区间不交")
        signs = {o: [data[o, "disk_0"]["sign"], data[o, "disk_1"]["sign"]]
                 for o in ["all", *map(str, ORBITS)]}
        gaps = []
        for i in (0, 1):
            for o in signs:
                raw, legal = data[o, f"raw_{i}"], data[o, f"disk_{i}"]
                require(legal["admissible"] and raw["support_sha256"] == legal["support_sha256"]
                        == data[o, "zero"]["support_sha256"], "见证资格或支持变更")
                gaps.append(max(abs(Q(raw["lower_m"])-Q(legal["upper_m"])),
                                abs(Q(raw["upper_m"])-Q(legal["lower_m"]))))
        result[r] = dict(signs=signs, both_signs=set(signs["all"]) == {"negative", "positive"},
                         max_raw_disk_difference_cap_m=str(max(gaps)))
    return result


def csv_bytes(items):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue().encode()


def receipt_zero(beams, values, cases):
    gaps = []
    for use, p in cases.values():
        terms = []
        for e in use:
            y = (values[e.b]-values[e.a])/1000.
            x, z = beams[e.a].disc, beams[e.b].disc
            i, j = map(METHODS.index, METHOD)
            terms.append((abs(z[i]-x[i]-y)-abs(z[j]-x[j]-y))/e.inv_weight)
        gaps.append(abs(math.fsum(terms)-float(p["nominal_m"])))
    require(max(gaps) <= 1e-12, "回执原点与 SP01 不合")
    return max(gaps)


def run(root):
    receipts, beams, edges, radii, values, audit = get_inputs()
    cases = subsets(receipts, beams, edges, radii, values)
    audit["partition"] = {r: dict(counts=obj["aggregate"]["counts"],
                                   weight=obj["aggregate"]["weight_exact"]) for r, obj in radii.items()}
    audit["max_receipt_nominal_gap_m"] = receipt_zero(beams, values, cases)
    specs, shifts = vectors(cases)
    obs, audit["integration"] = integrate(root, receipts, beams, cases, specs)
    table = summarize(obs, cases, values, shifts)
    audit["certified"] = checks(table)
    outputs = {"directions.csv": csv_bytes(shifts), "verification.csv": csv_bytes(table)}
    audit["sha256"] = {name: sha(data) for name, data in outputs.items()}
    outputs["audit.json"] = encode(audit)
    return outputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="获授权的项目根")
    ap.add_argument("--save", action="store_true", help="首次生成。默认比对已存结果")
    args = ap.parse_args()
    files = run(args.root.resolve(strict=True))
    if args.save:
        require(not any((HERE/name).exists() for name in files), "禁止覆盖")
    for name, data in files.items():
        if args.save:
            with (HERE/name).open("xb") as f:
                f.write(data)
        require((HERE/name).read_bytes() == data, "结果不匹配 "+name)
        print(name, sha(data))
