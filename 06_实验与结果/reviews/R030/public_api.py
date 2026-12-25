"""纯内存的 E008 公开回执接口。无路径、无数组文件、无观测输入。"""
from collections import Counter
from hashlib import sha256
import json
import math
import re

from pairs import Beam, Edge, CONTROLS, METHODS, overview, require, rows

ORBITS = (1028, 1723, 2593, 5200, 6243, 7460, 8155, 8850)
SCHEMA = "E008.image-only.1"
KEYS = tuple(f"{i:03d}" for i in range(1, 220))
TOL = 1e-9*1.5*math.sqrt(2)


def encode(x):
    return (json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)+"\n").encode()


def sha(data):
    return sha256(data).hexdigest()


def pin(h):
    require(type(h) is str and re.fullmatch("[0-9a-f]{64}", h), "摘要格式")
    return h


def verify(data, expected):
    require(type(data) is bytes and sha(data) == pin(expected), "签名不合")
    value = json.loads(data.decode("utf-8"))
    require(encode(value) == data, "非规范 JSON 或重复键")
    return value


def binding(station, job):
    return dict(schema=SCHEMA, role="evaluation", job_sha256=job, position=station,
                methods=list(METHODS), masks=["common", "fixed"], pids=["M1113965174RC", "M1113986482RC"],
                frame="MOON_ME_DE421", reference_radius_m=1737400, height_unit="m",
                shape=[129, 129], axes=["south", "east"], step_m=1.5, kernel="P1-uniform-disc",
                diameter_m=5., pressure_radii_m=[3, 6], pressure_axis_m=[.75*i for i in range(-8, 9)])


def vector(s, name, ok):
    t = s[name+"_m"]
    require(type(t) is list and len(t) == len(METHODS) and s[name+"_full"] is ok, "共同支持")
    if ok:
        require(all(type(v) in (float, int) and math.isfinite(v) for v in t), "非有限读出")
        return tuple(t)
    require(all(v is None for v in t), "缺失仍有估计")
    return None


def parse(public_index, receipt_bytes, expected):
    """public_index 为精确字节，receipt_bytes 仅含 001 至 219 三位键与各自字节。"""
    index = verify(public_index, expected)
    job = pin(index["job_sha256"])
    require(index["schema"] == SCHEMA and sha(encode(index["job"])) == job, "批次")
    require([r["key"] for r in index["records"]] == list(KEYS) and set(receipt_bytes) == set(KEYS), "站序")
    beams, edges, orbits, seen = [], [], Counter(), set()
    for entry in index["records"]:
        k = entry["key"]
        obj = verify(receipt_bytes[k], entry["receipt_sha256"])
        b = obj["binding"]
        st = b["position"]
        require(encode(b) == encode(binding(st, job)) and obj["signature"] == sha(encode(b)), "绑定")
        site, orbit = st["site"], st["orbit"]
        state = obj["result"]["status"]
        require(k == st["key"] and site == entry["site"] and site not in seen and
                type(state) is str and state and state == entry["status"] and orbit in ORBITS, "站点")
        for name in ("maps.npz", "pressure.npz"):
            pin(obj["files"][name]["sha256"])  # 仅校验 JSON 声明格式，不访问这些文件。
        orbits[orbit] += 1
        seen.add(site)
        require([s["key"] for s in obj["spots"]] == st["point_keys"] and
                len(obj["same_edges"]) == st["same_edges"], "束序或同帧边数")
        keys, groups = set(), set()
        for s in obj["spots"]:
            u = s["common"]
            q = u["clearance_m"]
            require(q is None or (type(q) in (float, int) and math.isfinite(q) and q >= 0), "净空")
            good = bool(q is not None and q > 2.5+TOL)
            disc = vector(u, "disc", good)
            point = vector(u, "point", bool(q is not None and q > TOL))
            require(state == "ok" or (point is None and disc is None), "失败站有读数")
            require(len(s["es_m"]) == 2 and all(math.isfinite(z) for z in s["es_m"]), "盘坐标")
            reason = "" if good else state if state != "ok" else (u.get("reason") or "support")
            require((s["record"], s["spot"]) not in keys, "束号重复")
            keys.add((s["record"], s["spot"]))
            groups.add(s["record"])
            beams.append(Beam(s["key"], orbit, site, s["record"], s["spot"], tuple(s["es_m"]), disc, point, reason))
        require(len(groups) == st["frames"], "站内帧数")
        for q in obj["same_edges"]:
            require(q["key_a"] in st["point_keys"] and q["key_b"] in st["point_keys"]
                    and 20 <= q["baseline_m"] <= 100, "站内基线")
            edges.append(Edge(q["key_a"], q["key_b"], q["inv_weight"], q["bin15"]))
    require(len(beams) == 1266 and len(edges) == 696 and set(orbits) == set(ORBITS), "设计分母")
    by_key = {s.key: s for s in beams}
    require(len(by_key) == len(beams), "束键重复")
    groups = {(s.orbit, s.frame, s.site) for s in beams}
    require(len(groups) == len({(o, f) for o, f, _ in groups}) == 612, "跨站重帧或漏帧")
    cells = Counter((by_key[e.a].site, by_key[e.a].frame, e.bin15) for e in edges)
    bins = Counter((s, f) for s, f, _ in cells)
    frames = Counter(s for s, _ in bins)
    require(len(bins) == 612, "同帧边缺帧")
    for e in edges:
        s, t = by_key[e.a], by_key[e.b]
        require(s.frame == t.frame and s.site == t.site and s.spot < t.spot, "同帧边端点")
        ij = (s.site, s.frame)
        denom = 8*orbits[s.orbit]*frames[s.site]*bins[ij]*cells[(*ij, e.bin15)]
        require(e.inv_weight == denom, "分层权重")
    require(len({(e.a, e.b) for e in edges}) == len(edges), "重复边")
    return beams, edges


def public_bounds(public_index, receipt_bytes, expected):
    beams, edges = parse(public_index, receipt_bytes, expected)
    out = {}
    for name in CONTROLS:
        records = rows(beams, edges, name)
        out[name] = dict(edges=records, totals=overview(records, ORBITS))
    return out
