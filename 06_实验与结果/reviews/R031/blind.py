"""R031 independent E008 finite-edge audit. Only explicit --relative accepts a sheet."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

REV = "599dc1194a350ab30783f62604551a3e362f438e"
HERE = Path(__file__).resolve().parent
BASE = "06_实验与结果/"
LOCK = BASE + "protocols/E008_sources.json"
STUDY = BASE + "protocols/E008.json"
PACK = BASE + "replication/E008_predictions/"
INDEX = PACK + "prediction.json"
SITES = "04_月球数据/lunokhod_sites/"
ORDER = "04_月球数据/lunokhod_rdr/key_index.csv"
TABLES = [SITES + n + ".csv" for n in ("centers", "points", "edges")]
ORBITS = (1028, 1723, 2593, 5200, 6243, 7460, 8155, 8850)
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
DOMAINS = ("common_disc", "fixed_disc", "common_point", "fixed_point")
CAPS = (1, 5, 20)
CONTROLS = ("inverse", "stereo", "prior", "joint", "plane")
HEADER = {
    "study": "E008", "origin": "NASA PDS LRO-L-LOLA-3-RDR-V1.0", "doi": "10.17189/1520652",
    "modification": "Nominated keys only. Subtracted first eligible reading per station. Integer mm."
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(x):
    return (json.dumps(x, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        check(len(pairs) == len(obj), "duplicate field")
        return obj

    def number(s):
        x = float(s)
        check(math.isfinite(x), "nonfinite")
        return x

    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=number, parse_constant=number)


def pinned():
    paths = [STUDY, LOCK, INDEX, *TABLES, ORDER] + [f"{PACK}{i:03}.json" for i in range(1, 220)]
    batch = "".join(f"{REV}:{p}\n" for p in paths).encode()
    buf = io.BytesIO(subprocess.run(["git", "--no-replace-objects", "cat-file", "--batch"],
                     cwd=HERE, input=batch, stdout=subprocess.PIPE, check=True).stdout)
    data = {}
    for name in paths:
        h = buf.readline().split()
        check(len(h) == 3 and h[1] == b"blob", name)
        n = int(h[2])
        data[name] = buf.read(n)
        check(len(data[name]) == n and buf.read(1) == b"\n", name)
    check(not buf.read(), "extra object")
    return data


def table(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    check(len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate column")
    for row in reader:
        check(None not in row and None not in row.values(), "bad csv")
        yield row


def check_registry(data):
    config, lock, manifest = (decode(data[path]) for path in (STUDY, LOCK, INDEX))
    want = dict(id="E008", sites=219, frames=612, beams=1266, same=696, cross=1883,
                orbits=list(ORBITS), methods=list(METHODS), cap_m=list(CAPS),
                requires_all_same=True, nominal_disk_m=5, radius_m=1737400,
                grid=[129, 129], axes=["south", "east"], step_m=1.5, frame="MOON_ME_DE421",
                primary="common D5 same-frame weighted MAE(inverse)-MAE(gs)")
    check(all(config[k] == v for k, v in want.items()), "protocol")
    for path in [*TABLES, STUDY, ORDER]:
        check(lock["scoring"][path] == sha(data[path]), path)
        if path != ORDER:
            check(lock["prediction"][path] == sha(data[path]), path)
    job = manifest["job"]
    check(job["freeze_sha256"] == sha(data[LOCK]) and job["prediction"] == lock["prediction"]
          and sha(canonical(job["assets"])) == lock["assets_sha256"]
          and sha(canonical(job)) == manifest["job_sha256"]
          and job["schema"] == manifest["schema"] == "E008.image-only.1", "job")
    return manifest


@dataclass(frozen=True)
class Edge:
    kind: str
    orbit: int
    site: str
    frames: tuple
    sector: int
    a: str
    b: str

    def chain(self):
        return self.orbit, self.site, self.frames, self.sector, (self.a, self.b)


def allocate(edges):
    """Equal shares down each occupied branch. Call separately for each kind."""
    branches = defaultdict(set)
    for e in edges:
        path = e.chain()
        for i, key in enumerate(path):
            branches[path[:i]].add(key)
    result = {}
    for e in edges:
        path = e.chain()
        denom = math.prod(len(branches[path[:i]]) for i in range(len(path)))
        result[e] = Fraction(1, denom)
    check(edges and len(result) == len(edges) and sum(result.values()) == 1
          and len({e.kind for e in edges}) == 1, "weight tree")
    return result


def separation(p, q):
    # Great-circle arc, initial bearing at p. Use half angles for short distances.
    lat, end = (math.radians(float(v["lat_n_deg"])) for v in (p, q))
    dx = math.radians(float(q["lon_e_deg"]) - float(p["lon_e_deg"]))
    half = math.sin(dx / 2)**2
    hav = math.sin((end - lat) / 2)**2 + math.cos(lat) * math.cos(end) * half
    d = 2 * 1737400 * math.asin(math.sqrt(hav))
    n = math.sin(end - lat) + 2 * math.sin(lat) * math.cos(end) * half
    az = math.degrees(math.atan2(math.cos(end) * math.sin(dx), n)) % 180
    return d, az


def geometry(data):
    centers, points, records = (list(table(data[p])) for p in TABLES)
    pts = {p["key"]: p for p in points}
    ordered = list(table(data[ORDER]))
    order = [r["key"] for r in ordered]
    check(len(centers) == len({c["site"] for c in centers}) == 219
          and len(order) == len(points) == len(pts) == 1266 and set(order) == set(pts)
          and all(pts[r["key"]]["site"] == r["site"] for r in ordered), "registry")
    by_site = defaultdict(list)
    times = {}
    for p in points:
        o, r, s = (int(p[f]) for f in ("orbit", "record", "spot"))
        check(p["key"] == f"{o}/{r}/{s}" and o in ORBITS and r > 0 and 1 <= s <= 5, p["key"])
        tick = int(p["met"]) * 2**32 + int(p["tick"])
        check(times.setdefault((o, r), (p["site"], tick)) == (p["site"], tick), "frame")
        by_site[p["site"]].append((r, s, p["key"]))
    check(len(times) == 612 and set(by_site) == {c["site"] for c in centers}, "frames")
    raw, neighbors = {}, defaultdict(set)
    for c in centers:
        site, o = c["site"], int(c["orbit"])
        keys = sorted(by_site[site])
        check([k for _, _, k in keys] == c["point_keys"].split("|")
              and len(keys) == int(c["point_count"])
              and all(int(pts[k]["orbit"]) == o for _, _, k in keys), site)
        frames = sorted({r for r, _, _ in keys})
        check(1 <= len(frames) == int(c["frames"]) <= 3 and frames[0] == int(c["first_record"]), site)
        for a, b in zip(frames, frames[1:]):
            gap = (times[o, b][1] - times[o, a][1]) / 2**32
            check(b == a + 1 and .030 <= gap <= .045, "time gap")
        counts = Counter()
        for (i, _, a), (j, _, b) in combinations(keys, 2):
            d, az = separation(pts[a], pts[b])
            if 20 <= d <= 100:
                kind = "same" if i == j else "cross"
                e = Edge(kind, o, site, (i, j), int(az // 15), a, b)
                raw[a, b] = (e, d, az)
                counts[kind] += 1
                neighbors[kind, a].add(b)
                neighbors[kind, b].add(a)
        check(all(counts[k] == int(c[k + "_edges"]) for k in ("same", "cross")), site)
    for k, p in pts.items():
        for kind in ("same", "cross"):
            other = p[kind + "_keys"].split("|") if p[kind + "_keys"] else []
            check(len(other) == len(set(other)) and set(other) == neighbors[kind, k], k)
    weights = {}
    for kind, count in (("same", 696), ("cross", 1883)):
        edges = [e for e, _, _ in raw.values() if e.kind == kind]
        check(len(edges) == count and {e.orbit for e in edges} == set(ORBITS), kind)
        w_kind = allocate(edges)
        site_mass = defaultdict(Fraction)
        for e, value in w_kind.items():
            site_mass[e.site] += value
        for c in centers:
            denom = c[kind + "_inv_weight"]
            check(site_mass[c["site"]] == (Fraction(1, int(denom)) if denom else 0),
                  "station weight " + c["site"])
        weights.update(w_kind)
    out, diffs = {}, []
    for row in records:
        e, d, az = raw[row["key_a"], row["key_b"]]
        w = weights[e]
        check(e not in out and e.site == row["site"] and e.kind == row["kind"]
              and e.orbit == int(row["orbit"]) and e.sector == int(row["bin15"])
              and e.frames[1] - e.frames[0] == int(row["delta_record"])
              and w == Fraction(1, int(row["inv_weight"])), "bad edge " + e.a)
        diffs.append((abs(d - float(row["distance_m"])), abs(az - float(row["az_mod180_deg"])),
                      abs(float(w) - float(row["weight"]))))
        out[e] = w
    err = [max(col) for col in zip(*diffs)]
    check(out == weights and err[0] <= 5.1e-7 and err[1] <= 5.1e-7 and err[2] <= 1e-17, err)
    return centers, pts, order, out, err


@dataclass
class Bundle:
    points: dict
    order: list
    weights: dict
    status: dict
    values: dict
    metadata: dict

    def blocked(self, key):
        if self.status[self.points[key]["site"]] != "ok":
            return "prediction_missing"
        if self.values["fixed_point"][key] is None:
            return "support_incomplete"
        return ""


def vector(row, domain, ok):
    mask, form = domain.split("_")
    full = row[mask][form + "_full"]
    vals = row[mask][form + "_m"]
    check(type(full) is bool and isinstance(vals, list) and len(vals) == len(METHODS), "six-vector")
    if not full:
        check(all(x is None for x in vals), "partial or invented prediction")
        return None
    check(ok and all(type(x) in (int, float) and math.isfinite(x) for x in vals)
          and row[mask]["point_full"] is True and row["fixed"][form + "_full"] is True,
          "bad support nesting or value")
    return tuple(vals)


def bundle():
    data = pinned()
    index = check_registry(data)
    centers, pts, order, weights, err = geometry(data)
    values = {d: {} for d in DOMAINS}
    status = {}
    for i, (c, r) in enumerate(zip(centers, index["records"], strict=True), 1):
        num, site = f"{i:03}", c["site"]
        raw = data[PACK + num + ".json"]
        obj = decode(raw)
        check(raw == canonical(obj) and sha(raw) == r["receipt_sha256"]
              and r["key"] == num and r["site"] == site
              and r["status"] == obj["result"]["status"], "receipt " + num)
        status[site] = r["status"]
        keys = c["point_keys"].split("|")
        pos = dict(key=num, site=site, frames=int(c["frames"]), orbit=int(c["orbit"]),
                   point_keys=keys, same_edges=int(c["same_edges"]),
                   lat_N=float(c["lat_n_deg"]), lon_E=float(c["lon_e_deg"]))
        binding = dict(position=pos, schema=index["schema"], job_sha256=index["job_sha256"],
                       role="evaluation", pids=["M1113965174RC", "M1113986482RC"],
                       methods=list(METHODS), masks=["common", "fixed"], diameter_m=5,
                       kernel="P1-uniform-disc", frame="MOON_ME_DE421", reference_radius_m=1737400,
                       height_unit="m", shape=[129, 129], step_m=1.5, axes=["south", "east"])
        b = obj["binding"]
        check(sha(canonical(b)) == obj["signature"]
              and all(b[k] == v for k, v in binding.items()), "binding " + num)
        for key, spot in zip(keys, obj["spots"], strict=True):
            p = pts[key]
            check(key == spot["key"] and int(p["record"]) == spot["record"]
                  and int(p["spot"]) == spot["spot"] and float(p["lat_n_deg"]) == spot["lat_N"]
                  and float(p["lon_e_deg"]) == spot["lon_E"], "point " + key)
            for d in DOMAINS:
                values[d][key] = vector(spot, d, r["status"] == "ok")
    check(all(set(v) == set(order) for v in values.values()), "coverage")
    meta = dict(revision=REV, lock_sha256=sha(data[LOCK]), index_sha256=sha(data[INDEX]),
                job_sha256=index["job_sha256"], receipts=len(centers), points=len(pts),
                max_delta=dict(distance_m=err[0], bearing_deg=err[1], weight=err[2]))
    return Bundle(pts, order, weights, status, values, meta)


def parse_sheet(pack, sheet):
    check(type(sheet) is dict and set(sheet) == {*HEADER, "records"}
          and all(sheet[k] == v for k, v in HEADER.items()), "sheet header or units")
    rows = sheet["records"]
    check(type(rows) is list and len(rows) == len(pack.order), "sheet length")
    seen, mm, issues = set(), {}, {}
    for k, r in zip(pack.order, rows, strict=True):
        check(type(r) is dict and set(r) == {"key", "relative_mm", "flags"} and k == r["key"],
              "key order or row schema")
        site, blocked = pack.points[k]["site"], pack.blocked(k)
        f, x = r["flags"], r["relative_mm"]
        allowed = [[blocked]] if blocked else [[], ["radius_nonpositive"], ["radius_missing"]]
        check(f in allowed, "flag mismatch")
        if f:
            check(x is None, "flagged value")
            issues[k] = f[0]
        else:
            check(type(x) is int and abs(x) < 2**31, "invalid integer mm")
            check(site in seen or x == 0, "first valid reading is not zero")
            seen.add(site)
        mm[k] = x
    return mm, issues


def artificial(pack, mode, omit=()):
    """Synthetic fixture only. Does not use any predicted height to form a reference."""
    anchors, rows = {}, []
    for k in pack.order:
        site = pack.points[k]["site"]
        reason = pack.blocked(k)
        if not reason and (mode == "absent" or k in omit):
            reason = "radius_missing"
        x = None
        if not reason:
            o, frame, beam = map(int, k.split("/"))
            raw = 0 if mode == "flat" else (17 * o + 41 * frame + 257 * beam) % 1703
            x = raw - anchors.setdefault(site, raw)
        rows.append(dict(key=k, flags=[reason] if reason else [], relative_mm=x))
    return dict(HEADER, records=rows)


def reference(e, mm):
    a, b = mm[e.a], mm[e.b]
    return None if a is None or b is None else (b - a) / 1000


@dataclass(frozen=True)
class Line:
    e: Edge
    w: Fraction
    pred: tuple | None  # b-a, all six channels have the same support
    endpoint: tuple | None  # C for each channel versus gs
    y: float | None
    drop: str
    flags: tuple


G = METHODS.index("gs")


def lines(pack, domain, kind, ref=None):
    values = pack.values[domain]
    for e, w in pack.weights.items():
        if e.kind != kind:
            continue
        a, b = values[e.a], values[e.b]
        pred = endpoint = y = None
        flags = ("", "")
        if ref is not None:
            mm, issues = ref
            y = reference(e, mm)
            flags = (issues.get(e.a, ""), issues.get(e.b, ""))
        if a is None or b is None:
            state = pack.status[e.site]
            drop = state if state != "ok" else "support"
        else:
            pred = tuple(v - u for u, v in zip(a, b, strict=True))
            endpoint = tuple(abs(u - a[G]) + abs(v - b[G]) for u, v in zip(a, b, strict=True))
            drop = "reference" if ref is not None and y is None else ""
        yield Line(e, w, pred, endpoint, y, drop, flags)


def scopes(group):
    yield "all", group
    for o in ORBITS:
        yield str(o), [r for r in group if r.e.orbit == o]
        yield f"omit_{o}", [r for r in group if r.e.orbit != o]


def mass(rows):
    return sum((r.w for r in rows), Fraction())


def graph(rows):
    """Incidence rank = number of used vertices minus connected components."""
    parent, degree = {}, Counter()

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for r in rows:
        a, b = r.e.a, r.e.b
        for k in (a, b):
            degree[k] += 1
            parent.setdefault(k, k)
        parent[root(a)] = root(b)
    rank = len(parent) - len({root(k) for k in parent})
    return dict(keys=len(parent), rank=rank, max_degree=max(degree.values(), default=0),
                reused_keys=sum(x > 1 for x in degree.values()))


def coverage(group, keep):
    total, active = mass(group), mass(keep)
    info = dict(edges=len(group), kept=len(keep), missing=len(group) - len(keep),
                weight=str(total), retained=str(active), lost=str(total - active),
                retention=float(active / total), all_edges_available=len(group) == len(keep))
    for label, rows in (("", group), ("kept_", keep)):
        for n, name in enumerate(("orbits", "sites", "groups", "bins"), 1):
            info[label + name] = len({r.e.chain()[:n] for r in rows})
        info.update({label + k: v for k, v in graph(rows).items()})
    for reason in ("weak", "ambiguous", "line_limit", "support", "reference"):
        lost = [r for r in group if r.drop == reason]
        info[reason + "_edges"] = len(lost)
        info[reason + "_weight"] = str(mass(lost))
    check(sum(v for k, v in info.items() if k.endswith("_edges")) == info["missing"]
          and sum(Fraction(v) for k, v in info.items() if k.endswith("_weight")) == total - active,
          "drop causes")
    return info


def ratio(x, y):
    return x / y if y else None


def metrics(keep, index, scored, complete):
    """One method and its matched contrast against GS. Original mass throughout."""
    w = float(mass(keep))

    def integrate(f):
        return math.fsum(float(r.w) * f(r) for r in keep)

    def parts(key, value):
        return {key + "_orig_m": value, key + "_cond_m": ratio(value, w)}

    def signed(r, j=index):
        return r.pred[j] - r.y

    def gain(r):
        return abs(signed(r)) - abs(signed(r, G))

    out = {}
    if scored:
        mae = integrate(lambda r: abs(signed(r)))
        out.update(parts("mae", mae))
        out.update(parts("mean_error", integrate(signed)))
        out["full_scope_mae_m"] = ratio(mae, w) if complete else None
    if index != G:
        c = integrate(lambda r: r.endpoint[index])
        d = integrate(lambda r: abs(r.pred[index] - r.pred[G]))
        check(d <= c + 1e-10, "distance exceeds endpoint sum")
        out.update(parts("C", c), D_over_C=ratio(d, c))
        out.update(parts("D", d))
        if scored:
            t = integrate(lambda r: abs(gain(r)))
            g = integrate(gain)
            inside = [r for r in keep if min(r.pred[index], r.pred[G]) < r.y
                      < max(r.pred[index], r.pred[G])]
            inside_w = mass(inside)
            check(abs(g) <= t + 1e-10 and t <= d + 1e-10, "loss inequality")
            check(abs(g - (mae - integrate(lambda r: abs(signed(r, G))))) <= 1e-10,
                  "paired gain")
            out.update(parts("T", t), T_over_D=ratio(t, d))
            out.update(parts("G", g), G_over_T=ratio(g, t))
            out.update(full_scope_gain_m=ratio(g, w) if complete else None, between=len(inside),
                       between_mass=str(inside_w), between_fraction=ratio(float(inside_w), w))
    return out


def intervals(row, j, cap):
    """Service and latent bounds for a single matched contrast (control - GS)."""
    if row.pred is None:  # paired abstention, no asymmetric support under this contract
        return 0, 0, -cap, cap
    x, z = row.pred[j], row.pred[G]
    if row.y is None:
        delta = min(abs(x - z), cap)
        return -delta, delta, -delta, delta
    g = min(abs(x - row.y), cap) - min(abs(z - row.y), cap)
    return g, g, g, g


def bounds(group, j, cap):
    # Sum edge extrema as outer bounds only. Coupled unknown endpoints can narrow these.
    items = [[], [], [], []]
    for r in group:
        for bucket, v in zip(items, intervals(r, j, cap), strict=True):
            bucket.append(float(r.w) * v)
    return dict(zip(("service_lo_m", "service_hi_m", "latent_lo_m", "latent_hi_m"),
                    map(math.fsum, items), strict=True))


def audit(pack):
    result = dict(pack.metadata, mode="prediction_only", sites_by_status=dict(Counter(pack.status.values())),
                  common_fixed_identical={t: pack.values["common_" + t] == pack.values["fixed_" + t]
                                          for t in ("disc", "point")},
                  point_eligibility=dict(Counter(pack.blocked(k) or "eligible" for k in pack.order)),
                  methods=METHODS, domains={}, same_common_disc_vs_gs={})
    for d in DOMAINS:
        vals = pack.values[d]
        result["domains"][d] = dict(usable_points=sum(v is not None for v in vals.values()))
        for kind in ("same", "cross"):
            group = list(lines(pack, d, kind))
            keep = [r for r in group if not r.drop]
            out = coverage(group, keep)
            out.update(reference_edges=None, reference_weight=None)
            out["record_gaps"] = dict(Counter(r.e.frames[1] - r.e.frames[0] for r in group))
            out["kept_record_gaps"] = dict(Counter(r.e.frames[1] - r.e.frames[0] for r in keep))
            result["domains"][d][kind] = out
            if (d, kind) == ("common_disc", "same"):
                for name, rows in scopes(group):
                    if not name.startswith("omit"):
                        usable = [r for r in rows if not r.drop]
                        result["same_common_disc_vs_gs"][name] = {
                            m: metrics(usable, METHODS.index(m), False, False) for m in CONTROLS}
    return result


def tabulate(pack, ref, label, fmt):
    for domain in DOMAINS:
        for kind in ("same", "cross"):
            group = list(lines(pack, domain, kind, ref))
            context = dict(source=label, domain=domain, kind=kind)
            if fmt == "edges":
                for row in group:
                    e = row.e
                    rec = dict(context, orbit=e.orbit, site=e.site, a=e.a, b=e.b,
                               sector=e.sector, weight=str(row.w), excluded=row.drop)
                    if ref is not None:
                        rec.update(flag_a=row.flags[0], flag_b=row.flags[1], reference_m=row.y)
                    for j, m in enumerate(METHODS):
                        rec[m + "_m"] = row.pred[j] if row.pred is not None else None
                        if ref is not None:
                            rec[m + "_error_m"] = None if row.drop else row.pred[j] - row.y
                    yield rec
                continue
            for name, rows in scopes(group):
                keep = [r for r in rows if not r.drop]
                base = dict(context, scope=name)
                if fmt == "coverage":
                    detail = coverage(rows, keep)
                    if ref is None:
                        detail.update(reference_edges=None, reference_weight=None)
                    yield dict(base, shared_methods="|".join(METHODS), **detail)
                    continue
                base.update(edges=len(rows), kept=len(keep), weight=str(mass(rows)),
                            retained=str(mass(keep)), complete=len(rows) == len(keep))
                if fmt == "measures":
                    for j, method in enumerate(METHODS):
                        fields = metrics(keep, j, ref is not None, base["complete"])
                        yield dict(base, method=method, vs="" if j == G else "gs", **fields)
                elif fmt == "limits":
                    for m in CONTROLS:
                        for cap in CAPS:
                            yield dict(base, method=m, vs="gs", cap_m=cap,
                                       **bounds(rows, METHODS.index(m), cap))


def write_csv(rows, stream):
    # The first row is a control. GS rows leave paired fields blank.
    first = next(rows)
    writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--demo", choices=("flat", "pattern", "absent"))
    src.add_argument("--relative", type=Path, help="Explicit approved sheet only, no search")
    parser.add_argument("--format", choices=("audit", "coverage", "measures", "limits", "edges"))
    args = parser.parse_args(argv)
    requested = args.demo or args.relative
    fmt = args.format or ("measures" if requested else "audit")
    if requested and fmt == "audit":
        parser.error("audit is prediction-only")
    pack = bundle()
    if fmt == "audit":
        print(json.dumps(audit(pack), indent=2, sort_keys=True, allow_nan=False))
        return
    label, ref = "prediction_only", None
    if args.demo:
        ref = parse_sheet(pack, artificial(pack, args.demo))
        label = "synthetic_" + args.demo
    if args.relative:
        raw = args.relative.read_bytes()
        ref = parse_sheet(pack, decode(raw))
        label = "sheet_sha256_" + sha(raw)
    write_csv(tabulate(pack, ref, label, fmt), sys.stdout)


if __name__ == "__main__":
    main()
