"""R027 pre-comparison stage. Pinned Git blobs only. Python 3.12 standard library."""
import csv
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REV = "4749b01a01bbe936d9997024d75639ccebfd9192"
HERE = Path(__file__).resolve().parent
EX = "06_实验与结果/"
PRO = EX+"protocols/E007"
PRED = EX+"replication/E007_predictions/"
REL = EX+"replication/E007_release/"
WIT = EX+"reviews/R022/"
GEO = "04_月球数据/lalt_orbit/track_windows.csv"
DAYS = ("20080312", "20080629", "20080326")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
OTHERS = ("inverse", "joint", "prior", "stereo")
IDS = [(day, start+i) for day, start, n in zip(DAYS, (47475, 70366, 16923), (53, 53, 48))
       for i in range(n)]
PRED_FILES = [PRED+f"{i:03}.json" for i in range(1, 155)]
DOCS = [PRO+suffix for suffix in (".json", "_实施.md", "_开发约定.md", "_人工复核.md", "_人工复核修订.md")]
PLAN = PRO+"_sources.json"
INDEX = PRED+"prediction.json"
FILES = [*DOCS, PLAN, GEO, INDEX, *PRED_FILES, WIT+"witness.json", WIT+"review.json",
         REL+"claim.json", REL+"release.json", REL+"observations.json"]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_fixed():
    """One exact whitelist, one commit. Do not list or extract a containing directory."""
    names = "".join(f"{REV}:{p}\n" for p in FILES)
    result = subprocess.run(["git", "cat-file", "--batch"], cwd=HERE, input=names.encode(),
                            check=True, stdout=subprocess.PIPE)
    stream = io.BytesIO(result.stdout)
    blobs = {}
    for path in FILES:
        header = stream.readline().split()
        require(len(header) == 3 and header[1] == b"blob", path)
        raw = stream.read(int(header[2]))
        require(len(raw) == int(header[2]) and stream.read(1) == b"\n", path)
        blobs[path] = raw
    require(stream.read() == b"" and len(blobs) == len(FILES), "extra or repeated input")
    return blobs


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return sha((json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode())


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate JSON key")
    return d


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def inspect_packet(packet, item, label):
    r, maps = packet["result"], packet["maps"]
    require(packet["key"] == label and item["status"] == r["status"], label)
    require(canonical(item["binding"]) == packet["signature"], label+" signature")
    require(all(re.fullmatch("[0-9a-f]{64}", k) for k in maps.values()), label+" map digests")
    require(item["masks"] == {k: maps.get(k) for k in ("common", "fixed")}, label+" mask binding")
    views = r["h0_proxy"]["views"]
    category = ("partial" if min(v["n"] for v in views) < .95*129**2 else
                "dim" if min(v["p50"] for v in views) < .02 else
                "low_contrast" if min(v["p90"]-v["p10"] for v in views) < .01 else "other")
    require(category == r["h0_proxy"]["category"], label+" proxy")
    choice, extra = r["chosen"], r["sparse"]
    sparse = "unavailable"
    if choice and extra["status"] == "ok":
        conflict = (abs(choice["height_m"]-extra["height_m"]) > 30
                    or abs(choice["bias_px"]-extra["bias_px"]) > 1.5)
        sparse = "conflict" if conflict else "consistent"
    require(sparse == extra["comparison"], label+" sparse")
    support, domains = r["native_support"], r["estimands"]
    if r["status"] != "ok":
        require((support, domains, maps) == ({}, {}, {}), label+" failure")
        return
    require(set(domains) == {"common", "fixed"} and set(support) == set(METHODS), label)
    require(r["counts"]["common"] <= r["counts"]["fixed"] <= 97**2, label+" subset")
    for domain, readings in domains.items():
        require(set(readings) == set(METHODS), label)
        for m, e in readings.items():
            c = e["clearance_m"]
            require(0 <= c <= 96 and e["n"] == r["counts"][domain], label+" clearance/count")
            require(c == readings["plane"]["clearance_m"], label+" common distance")
            for d in (30, 40, 50):
                eligible = c > .75*d
                require(e[f"nominal{d}"] is eligible, label+" aperture")
                for kernel in ("d", "g"):
                    value = e[f"{kernel}{d}_m"]
                    require(finite(value) if eligible else value is None, label+" reading")
            require(e["guard40"] is (c > 80), label+" pressure support")
            if domain == "common":
                require(c <= domains["fixed"][m]["clearance_m"] and c <= support[m]["clearance_m"],
                        label+" mask distance monotonicity")
                require(support[m]["nominal40"] is (support[m]["clearance_m"] > 30), label+" native")
                if c > 80:
                    disks = e["disks"]
                    require(len(disks) == 3 and all(len(v) == 17 and all(map(finite, v)) for v in disks),
                            label+" grid")
                    reference = [e["d40_m"], *e["shifted40_m"]]
                    require(all(abs(v-w) < 1e-8 for v, w in zip(reference, disks[1][:1]+disks[1][9:],
                                                                strict=True)), label+" pressure readings")
                else:
                    require(e["disks"] is None, label+" rejected pressure")
        for m in ("prior", "gs", "inverse", "joint"):
            if readings[m]["d40_m"] is not None:
                require(abs(readings[m]["d40_m"]-readings["stereo"]["d40_m"]) <= 2.501, label+" bound")


def inputs():
    raw = read_fixed()
    obj = {p: json.loads(b, object_pairs_hook=unique) for p, b in raw.items() if p.endswith(".json")}
    cfg, lock, idx = obj[PRO+".json"], obj[PLAN], obj[INDEX]
    witness, review = obj[WIT+"witness.json"], obj[WIT+"review.json"]
    claim, release, obs = (obj[REL+k+".json"] for k in ("claim", "release", "observations"))
    require(tuple(cfg["methods"]) == METHODS and cfg["radius_m"] == 1737400
            and cfg["height"] == "radial_m" and cfg["contrast"] == "MAE(inverse)-MAE(gs)"
            and cfg["aggregation"] == "equal_pass" and cfg["nominal_diameter_m"] == 40, "protocol")
    require([(d, start+i) for d, start, n in cfg["order"] for i in range(n)] == IDS, "roster")
    for p in [GEO, *DOCS]:
        require(sha(raw[p]) == (lock["prediction"] | lock["scoring"])[p], p)
    for p, codes in [
        (PLAN, [idx["job"]["freeze_sha256"], release["freeze_sha256"], witness["freeze_sha256"],
                claim["plan_sha256"], review["freeze_sha256"]]),
        (INDEX, [release["predictions_sha256"], claim["predictions_sha256"], witness["prediction_sha256"]]),
        (REL+"observations.json", [release["reference_sha256"]]),
        (REL+"claim.json", [release["claim_sha256"]]),
        (WIT+"review.json", [witness["review_sha256"]]),
        (WIT+"witness.json", [release["witness_sha256"], claim["witness_sha256"]]),
    ]:
        require(set(codes) == {sha(raw[p])}, p+" links")
    job = canonical(idx["job"])
    require(sha(raw[INDEX]) == canonical(idx) and job == witness["job_sha256"] == review["job_sha256"]
            and idx["job"]["prediction"] == lock["prediction"]
            and canonical(idx["job"]["assets"]) == lock["asset_set_sha256"], "job")
    require(release["id"] == claim["id"] == obs["study"] == witness["study"] == "E007"
            and release["n"] == claim["n"] == witness["n"] == cfg["registered_rows"] == 154
            and witness["approved"] is True and obs["origin"] == "ISAS/JAXA", "receipt")
    geo = list(csv.DictReader(io.StringIO(raw[GEO].decode())))
    days = {d: [] for d in DAYS}
    failures, map_count = {}, 0
    for i, (key, p, item, g, y) in enumerate(zip(IDS, PRED_FILES, idx["records"], geo, obs["records"],
                                                strict=True), 1):
        label = f"{i:03d}"
        require((g["date"], int(g["row"])) == key == (y["day"], y["row"]), label+" order")
        pos = {k: g[k] for k in ("date", "row", "utc", "lon_E", "lat_N")}
        require(item["binding"] == dict(position=pos, sequence=i, id="E007", stage="image-only",
                role="evaluation", frame="MOON_ME_DE421", axes=["south", "east"], reference_radius_m=1737400,
                shape=[97, 97], step_m=2, methods=list(METHODS), masks=["common", "fixed"],
                height_unit="m", job_sha256=job), label+" binding")
        packet = obj[p]
        require(sha(raw[p]) == item["receipt_sha256"] == canonical(packet), label+" bytes")
        inspect_packet(packet, item, label)
        map_count += len(packet["maps"])
        r = packet["result"]
        if r["status"] != "ok":
            failures[label] = r["status"]
        require(type(y["height_m"]) in (int, type(None)) and type(y["state_verified"]) is bool
                and type(y["status_next"]) in (bool, type(None)), label+" units/type")
        utc = datetime.fromisoformat(g["utc"])
        require(utc.strftime("%Y%m%d") == key[0], label+" date")
        blocked = datetime(2008, 3, 12, 1, 29, 52) <= utc <= datetime(2008, 3, 12, 3, 0, 8)
        days[key[0]].append(dict(row=key[1], utc=utc, lat=math.radians(float(g["lat_N"])),
            lon=math.radians(float(g["lon_E"])), ref=None if blocked else y["height_m"],
            checked=y["state_verified"], issues=y["issues"], state=y["status_next"],
            notices=y["state_notices"], flags=y["flags_next"], result=r))
    require(map_count == review["array_count"] and failures == review["failures"], "R022 inventory")
    return days, dict(sha256={p: sha(raw[p]) for p in (PLAN, INDEX, GEO, REL+"observations.json",
                      REL+"claim.json", REL+"release.json", WIT+"witness.json", WIT+"review.json")},
                      map_hash_count=map_count, receipts=len(PRED_FILES), allowed_blobs=len(raw))


def edges(rows):
    selections = defaultdict(list)
    gaps, distances = [], []
    last_right = -1
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        require(a["row"]+1 == b["row"], "broken original numbering")
        dt = (b["utc"]-a["utc"]).total_seconds()
        h = (math.sin((b["lat"]-a["lat"])/2)**2 + math.cos(a["lat"])*math.cos(b["lat"])
             * math.sin((b["lon"]-a["lon"])/2)**2)
        length = 2*1737400*math.asin(math.sqrt(h))
        distances.append(length)
        if not (0.9 <= dt <= 1.1 and 1350 <= length <= 1650):
            gaps.append(dict(left=a["row"], dt_s=dt, distance_m=length))
            continue
        if a["ref"] is None or b["ref"] is None or a["state"] is False:
            continue
        selections["edge"].append(i)
        if a["state"] is True and a["checked"] and b["checked"]:
            selections["checked"].append(i)
        selections["odd" if i % 2 == 0 else "even"].append(i)
        if i > last_right:
            selections["segments"].append(i)
            last_right = i+1
    require(rows[-1]["state"] is None, "cross-pass edge")
    selections["point"] = list(range(len(rows)))
    return selections, gaps


def value(row, method, channel):
    domain = "fixed" if channel == "fixed" else "common"
    r = row["result"]
    if r["status"] != "ok":
        return None
    e = r["estimands"][domain][method]
    if isinstance(channel, tuple):
        return e["disks"][channel[0]][channel[1]] if e["clearance_m"] > 80 else None
    if ((channel == "guard" and e["clearance_m"] <= 80)
            or (channel == "state" and not row["checked"])
            or (channel == "consistent" and r["sparse"]["comparison"] != "consistent")
            or (channel == "clean" and row["issues"])):
        return None
    return e[channel] if channel.endswith("_m") else e["d40_m"]


def residuals(rows, selection, channel, point):
    # Strict key alignment across all methods before computing any aggregate.
    lookup = {}
    for i in selection:
        a = rows[i]
        b = None if point else rows[i+1]
        if a["ref"] is None or (b and b["ref"] is None):
            continue
        y = a["ref"] if point else b["ref"]-a["ref"]
        r = {}
        for m in METHODS:
            x = value(a, m, channel)
            z = None if point else value(b, m, channel)
            if x is not None and (point or z is not None):
                r[m] = (x if point else z-x) - y
        require(len(r) in (0, 6) and all(map(finite, r.values())), "non-paired error")
        if r:
            lookup[a["row"]] = r
    return lookup


def describe(r):
    if not r:
        return dict(n=0, mae=None, rmse=None, bias=None, median=None, nmad=None, p95=None)
    med = statistics.median(r)
    absolute = sorted(map(abs, r))
    i, frac = divmod((len(r)-1)*95, 100)
    quantile = (absolute[i]*(100-frac) + absolute[min(i+1, len(r)-1)]*frac)/100
    return dict(n=len(r), mae=statistics.fmean(absolute), bias=statistics.fmean(r),
                rmse=math.sqrt(statistics.fmean(v*v for v in r)), median=med,
                nmad=1.4826*statistics.median(abs(x-med) for x in r), p95=quantile)


def average(x):
    return statistics.fmean(x) if x and None not in x else None


def contrast(table, method):
    return average([abs(r[method])-abs(r["gs"]) for r in table.values()])


def reduce_passes(tables, details=True):
    gains = {d: {m: contrast(rows, m) for m in OTHERS} for d, rows in tables.items()}
    ns = {d: len(rows) for d, rows in tables.items()}
    out = dict(n=ns, total=sum(ns.values()), by_day_gain=gains,
               gain={m: average([g[m] for g in gains.values()]) for m in OTHERS})
    if details:
        metrics = {d: {m: describe([x[m] for x in rows.values()]) for m in METHODS}
                   for d, rows in tables.items()}
        out.update(residual_stats_m=metrics,
                   equal_mae={m: average([x[m]["mae"] for x in metrics.values()]) for m in METHODS})
    return out


def coverage(rows, masks, gaps):
    def counts(function):
        return dict(Counter(function(row) for row in rows))

    def native(row, method):
        return row["result"]["native_support"].get(method, {}).get("nominal40", False)
    missing = defaultdict(list)
    for row in rows:
        if row["result"]["status"] != "ok":
            code = row["result"]["status"]
        elif value(row, "gs", "nominal") is None:
            code = "failed_nominal"
        elif value(row, "gs", "guard") is None:
            code = "nominal_only"
        else:
            continue
        missing[code].append(row["row"])
    p = {}
    for row in rows:
        key = row["result"]["h0_proxy"]["category"]
        item = p.setdefault(key, dict(all=0, nominal=0, guard=0))
        item["all"] += 1
        for c in ("nominal", "guard"):
            item[c] += int(value(row, "gs", c) is not None)
    return dict(planned=len(rows), gaps=gaps, accepted_geometry=len(rows)-1-len(gaps),
                checked_edges=len(masks["checked"]), raw_pairs=len(rows)-1,
                state_pairs=dict(Counter(str(x["state"]) for x in rows[:-1])),
                checked_points=sum(x["checked"] for x in rows),
                flags=sum(bool(x["notices"] or x["flags"]) for x in rows),
                diagnostics=dict(Counter(t for r in rows for t in r["issues"])),
                references=sum(x["ref"] is not None for x in rows),
                status=counts(lambda r: r["result"]["status"]),
                sparse=counts(lambda r: r["result"]["sparse"]["comparison"]),
                native={m: sum(native(r, m) for r in rows) for m in METHODS},
                missing=dict(missing), proxy=p)


def gain_radii(table, radius):
    # Extremize the signed advantage allowing a common reference error at each site.
    def ends(a, b):
        values = [abs(a-z)-abs(b-z) for z in (-radius, radius, a, b) if -radius <= z <= radius]
        return min(values), max(values)
    knots = [ends(r["inverse"], r["gs"]) for r in table.values()]
    return [average([k[i] for k in knots]) for i in (0, 1)]


def denominator_checks(days, tables):
    # In this release all references are present. Both methods share all non-deliveries.
    require(all(r["ref"] is not None for rows in days.values() for r in rows), "missing reference")
    output = {}
    for cap in (10, 50, 100):
        for m in OTHERS:
            service, missing, contamination_low, contamination_high = [], [], [], []
            for day, tab in tables.items():
                n = len(days[day])
                g = [min(abs(e[m]), cap)-min(abs(e["gs"]), cap) for e in tab.values()]
                service.append(math.fsum(g)/n)
                missing.append((n-len(tab))*cap/n)
                # At most one arbitrary loss-gap replacement per pass.
                contamination_low.append(service[-1]-(cap+max([0, *g]))/n)
                contamination_high.append(service[-1]+(cap-min([0, *g]))/n)
            a, b = average(service), average(missing)
            output[f"{m}_{cap}"] = dict(service=a, latent=[a-b, a+b],
                                         free_replacement=[average(contamination_low), average(contamination_high)])
    return output


def leverage(tables):
    records = {}
    for day, tab in tables.items():
        high = max(tab, key=lambda i: abs(tab[i]["gs"]))
        gaps = {i: abs(e["inverse"])-abs(e["gs"]) for i, e in tab.items()}
        shifts = [abs(e["gs"]-e["inverse"]) for e in tab.values()]
        records[day] = dict(max_abs_gs_left_or_point=high, signed_gs_m=tab[high]["gs"],
                            wins=sum(v > 0 for v in gaps.values()), ties=sum(v == 0 for v in gaps.values()),
                            max_abs_change=max(shifts), mean_abs_change=average(shifts),
                            omit_one_min=(math.fsum(gaps.values())-max(gaps.values()))/(len(tab)-1),
                            omit_one_max=(math.fsum(gaps.values())-min(gaps.values()))/(len(tab)-1))
    return records


def zero_shift(tables, radius):
    """One vertical shift per pass. Objective is affine between consecutive residual values."""
    limits = {}
    for day, table in tables.items():
        pairs = [(v["inverse"], v["gs"]) for v in table.values()]
        knots = {x for pair in pairs for x in pair if abs(x) < radius} | {-radius, radius}
        scores = [average([abs(a-z)-abs(b-z) for a, b in pairs]) for z in knots]
        limits[day] = [min(scores), max(scores)]
    return dict(by_day=limits, equal_range=[average([interval[j] for interval in limits.values()])
                                            for j in (0, 1)])


def changes(days, masks):
    result = {}
    for day, rows in days.items():
        a = residuals(rows, masks[day]["point"], "nominal", True)
        b = residuals(rows, masks[day]["point"], "guard", True)
        require(all(a[i] == e for i, e in b.items()), "pressure support changed readings")
        extra = {str(i): a[i]["gs"] for i in a if i not in b}
        tail = {str(i): r["gs"] for i, r in a.items() if abs(r["gs"]) >= 50}
        conflict = [r["row"] for r in rows if r["result"]["sparse"]["comparison"] == "conflict"]
        result[day] = dict(same_on_intersection=len(b), extra_gs_m=extra, tail_gs_m=tail,
                           conflict=conflict, reference_min=min(x["ref"] for x in rows),
                           reference_max=max(x["ref"] for x in rows))
    return result


def evaluate():
    days, identities = inputs()
    masks, cover = {}, {}
    for d, rows in days.items():
        masks[d], gaps = edges(rows)
        cover[d] = coverage(rows, masks[d], gaps)

    def select(channel, kind, group=DAYS):
        return {d: residuals(days[d], masks[d][kind], channel, kind == "point") for d in group}

    main, influence = {}, {}
    for channel in ("nominal", "guard"):
        for kind in ("point", "edge", "checked"):
            key = channel+"_"+kind
            tabs = select(channel, kind)
            main[key] = reduce_passes(tabs)
            if kind != "checked":
                influence[key] = leverage(tabs)
            if kind != "point":
                main["two_"+key] = reduce_passes({d: tabs[d] for d in DAYS[1:]})
    checks = {}
    for channel in ("center_m", "d30_m", "d50_m", "g30_m", "g40_m", "g50_m",
                    "state", "fixed", "consistent", "clean"):
        checks[channel] = reduce_passes(select(channel, "point"), details=False)
    for channel, kind in [("fixed", "edge"), ("clean", "edge"), ("nominal", "odd"), ("nominal", "even"),
                          ("nominal", "segments"), ("guard", "segments")]:
        checks[channel+"_"+kind] = reduce_passes(select(channel, kind), details=False)
    stress, candidate_pressure = {}, {}
    for mode in ("point", "edge"):
        for d, diameter in enumerate((20, 40, 60)):
            scenarios = [reduce_passes(select((d, j), mode), details=False) for j in range(17)]
            require(all(t["n"] == main["guard_"+mode]["n"] for t in scenarios), "pressure denominator")
            stress[mode+str(diameter)] = {m: [t["gain"][m] for t in scenarios] for m in OTHERS}
            if mode == "edge":
                candidate_pressure[str(diameter)] = [
                    average([t["by_day_gain"][day]["inverse"] for day in DAYS[1:]]) for t in scenarios]
    bounds = {}
    primary = select("nominal", "point")
    for radius in (.5, 1):
        intervals = [gain_radii(tab, radius) for tab in primary.values()]
        bounds[str(radius)] = [average([a[i] for a in intervals]) for i in (0, 1)]
    return dict(revision=REV, identities=identities, coverage=cover, main=main, diagnostics=checks,
                influence=influence, pressure=stress, point_perturbation_inverse=bounds,
                zero_shift={str(k): zero_shift(primary, k) for k in (5, 20)},
                selection=changes(days, masks), candidate_pressure=candidate_pressure,
                losses=denominator_checks(days, primary))


def output():
    return json.dumps(evaluate(), sort_keys=True, ensure_ascii=True, allow_nan=False,
                      indent=2)


if __name__ == "__main__":
    print(output())
