"""只加载登记的两个 Git 对象和 R030 授权入口。"""
from decimal import Decimal
from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"R030"))
from public_api import ORBITS, encode, sha
from signed_maps import public
from pairs import require

SP = "7e16ae8369e45e497f2a11afa542bbf66dab0afd9df1f898cf7d583c96ab6744"
REL = "6419a8d5d3f0dfeb37cb5a331ecc969edda1ee11b3d6ad43d428df9391fedf78"
REL_REV = "ddd574cefe2c471abd41d20db03b8ff86767d753"
CATS = ("available", "both_missing", "box_only", "reference_only")


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "重复键")
    return obj


def load(rev, name, expected):
    path = f"{rev}:06_实验与结果/replication/{name}"
    raw = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob", path], cwd=HERE)
    require(sha(raw) == expected, "对象字节 "+name)
    return json.loads(raw, parse_float=Decimal, object_pairs_hook=unique)


def get_inputs():
    rev = "bedeabd6b9a7827a922233a56b9f76671888368d"
    doc = load(rev, "E008_effect/SP01.json", SP)
    rel = load(REL_REV, "E008_release/relative.json", REL)
    receipts, beams, edges, audit = public()
    require(doc["prediction_sha256"] == audit["prediction_sha256"], "影像承诺")
    res = doc["result"]
    require((res["comparison"], res["domain"], res["mode"], res["schema"], res["support"]) ==
            ("inverse-gs", "disk_es_m", "track", "E008.SP01.1", "same/common/D5/box_full"),
            "压力文件定义")
    require(rel["study"] == "E008" and rel["modification"] ==
            "Nominated keys only. Subtracted first eligible reading per station. Integer mm.",
            "相对量定义")
    bkeys = {b.key for b in beams}
    values = {r["key"]: r["relative_mm"] for r in rel["records"]}
    require(len(values) == len(rel["records"]) and set(values) == bkeys, "相对量键")
    for r in rel["records"]:
        v = r["relative_mm"]
        require((type(v) is int and not r["flags"]) or (v is None and r["flags"] in
                (["prediction_missing"], ["support_incomplete"])), "相对量单位或资格")
    radii = res["radii"]
    require(set(radii) == {"3", "6"} and all(set(r["tracks"]) == set(map(str, ORBITS))
            for r in radii.values()), "半径和轨道")
    audit.update(sp01_revision=rev, sp01_sha256=SP, relative_revision=REL_REV, relative_sha256=REL)
    return receipts, {b.key: b for b in beams}, edges, radii, values, audit


def weight(e):
    return Q(1, e.inv_weight)


def subsets(receipts, beams, edges, radii, values):
    spots = {s["key"]: s for r in receipts.values() for s in r["spots"]}
    cases = {}
    for rad, obj in radii.items():
        groups = {k: [] for k in CATS}
        for e in edges:
            ref = all(values[p] is not None for p in (e.a, e.b))
            box = all(spots[p]["pressure"][rad]["box_full"] is True for p in (e.a, e.b))
            # 仅有一种资格时，SP01 的字段名指所缺的一侧。
            status = {(True, True): "available", (False, False): "both_missing",
                      (True, False): "box_only", (False, True): "reference_only"}[ref, box]
            groups[status].append(e)
        for track, r in [*obj["tracks"].items(), ("all", obj["aggregate"])]:
            part = {k: [e for e in g if track == "all" or str(beams[e.a].orbit) == track]
                    for k, g in groups.items()}
            require(r["counts"] == {k: len(g) for k, g in part.items()}
                    and sum(map(len, part.values())) == r["edges"], "四种资格计数")
            for k, g in part.items():
                w = sum(map(weight, g), Q())
                require(w == Q(r["weight_exact"][k]) and abs(float(w)-float(r["weight"][k])) < 1e-14,
                        "四种资格权重")
            use = part["available"]
            require(use and r["full"] is None and r["status"] == "partial_only", "完整性")
            require(all(beams[p].disc is not None for e in use for p in (e.a, e.b)), "名义盘缺失")
            cases[rad, track] = (use, r["partial"])
    return cases


def excess(xy, radius):
    return sum(z*z for z in xy)-radius**2


def vectors(cases):
    specs, log = {}, []
    for (rad, track), (_, p) in cases.items():
        if track == "all":
            continue
        radius = int(rad)
        shifts = p["shifts_es_m"]
        require(len(shifts) == 2 and all(len(s) == 2 for s in shifts), "见证数量")
        zero = (Q(), Q())
        specs[rad, track, "zero"] = (zero, zero)
        for i, shift in enumerate(shifts):
            dec = tuple(map(Q, shift))
            binary = tuple(Q(float(s)) for s in shift)
            ed, eb = (excess(z, radius) for z in (dec, binary))
            require(max(ed, eb) <= Q(1, 10**12), "超过舍入量级，不接受内缩")
            shrink = max(ed, eb) > 0
            f = 1-Q(1, 2**40) if shrink else Q(1)
            final, text = (tuple(s*f for s in z) for z in (binary, dec))
            rounded = tuple(Q(float(s)) for s in final)
            after = max(excess(z, radius) for z in (final, text, rounded))
            require(after <= 0, "内缩后仍越界")
            specs[rad, track, f"raw_{i}"] = (binary, dec)
            specs[rad, track, f"disk_{i}"] = (final, text)
            log.append(dict(radius_m=rad, orbit=track, index=i, east_m=str(shift[0]), south_m=str(shift[1]),
                            decimal_excess_m2=float(ed), binary_excess_m2=float(eb), shrink=shrink,
                            factor=str(f), disk_east_m=float(final[0]), disk_south_m=float(final[1]),
                            worst_disk_excess_m2=float(after)))
    require(len(log) == 32, "见证清单")
    return specs, log


def keyhash(es):
    return sha(encode([[e.a, e.b, e.inv_weight] for e in es]))
