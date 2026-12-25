"""E007 aggregate diagnostics. Pure scoring of pre-released reduced products only."""
from collections import Counter
from datetime import datetime
import importlib.util
from itertools import groupby
import math
from pathlib import Path
import sys

import numpy as np

from storage import ROOT, EX

DAYS = ("20080312", "20080629", "20080326")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
CONTROLS = ("inverse", "joint", "prior", "stereo")
READINGS = ("d40_m", "g40_m", "center_m", "d30_m", "d50_m", "g30_m", "g50_m")
spec = importlib.util.spec_from_file_location("risk_bounds", EX/"reviews/R016/score.py")
risk = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = risk
spec.loader.exec_module(risk)


def position(x):
    a, b = np.radians([x["lon"], x["lat"]])
    return np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])


def distance(a, b):
    u, v = position(a), position(b)
    return float(1737400.*np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)))


def quarantined(x):
    return "2008-03-12T01:29:52" <= x["utc"] < "2008-03-12T03:00:08.001"


def quality(x):
    if x["height_m"] is None:
        return "ts_missing"
    if quarantined(x):
        return "quarantine"
    return "ok"


def edge(a, b):
    if a["day"] != b["day"] or b["row"] != a["row"]+1:
        raise ValueError("nonadjacent positions")
    seconds = (datetime.fromisoformat(b["utc"])-datetime.fromisoformat(a["utc"])).total_seconds()
    gap = distance(a, b)
    state = a["status_next"]
    if not .90 <= seconds <= 1.10 or not 1350. <= gap <= 1650.:
        return "sampling"
    if quality(a) != "ok" or quality(b) != "ok" or state is False:
        return "quarantine"
    # None of the three passes has an established orbit/attitude processing arc.
    return "sensitivity" if a["day"] == DAYS[0] else "candidate"


def estimate(r, k, name="d40_m", domain="common"):
    if not r["estimates"]:
        return None
    q = r["estimates"][domain][k]
    if name == "guard":
        return q["d40_m"] if q["guard40"] else None
    if name == "strict_coverage":
        return q["d40_m"] if q["n"] >= .80*9409 else None
    if name == "sparse":
        return q["d40_m"] if r["witness"] == "consistent" else None
    if name == "state":
        return q["d40_m"] if r["state_verified"] else None
    if name == "clean":
        return q["d40_m"] if not r["issues"] else None
    if name.startswith("pressure_"):
        i, j = map(int, name.split("_")[1:])
        return q["disks"][i][j] if q["disks"] else None
    return q[name]


def reference(r):
    return r["height_m"] if quality(r) == "ok" else None


def error(r, k, name="d40_m", domain="common"):
    y = reference(r)
    z = estimate(r, k, name, domain)
    return z-y if y is not None and z is not None else None


def moments(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0, mae_m=None, rmse_m=None, median_m=None, bias_m=None, nmad_m=None, p95_abs_m=None)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite differences")
    med = np.median(x)
    return dict(n=len(x), mae_m=float(np.mean(abs(x))), rmse_m=float(np.sqrt(np.mean(x*x))),
                median_m=float(med), bias_m=float(np.mean(x)), nmad_m=float(1.4826*np.median(abs(x-med))),
                p95_abs_m=float(np.quantile(abs(x), .95)))


def errors(rows, k, name="d40_m", domain="common", select="point"):
    e = [error(r, k, name, domain) for r in rows]
    if select == "point":
        return [x for x in e if x is not None]
    if select == "segments":
        out, used = [], False
        for r,a,b in zip(rows[:-1], e[:-1], e[1:], strict=True):
            take = not used and r["edge_ok"]
            if take and a is not None and b is not None:
                out.append(b-a)
            used = take
        return out
    return [b-a for i, (a, b) in enumerate(zip(e, e[1:]))
            if a is not None and b is not None and rows[i]["edge_ok"] and
            (select != "disjoint" or i % 2 == 0) and
            (select != "state_edge" or rows[i]["status_next"] is True)]


def gain(values, baseline, selected="gs"):
    a, b = values[baseline], values[selected]
    if a["n"] != b["n"]:
        raise ValueError("wrong support")
    if not a["n"]:
        return None
    return a["mae_m"]-b["mae_m"]


def total(groups, name="d40_m", domain="common", select="point"):
    passes, deltas = {}, {}
    for day, rows in groups.items():
        methods = {k: moments(errors(rows, k, name, domain, select)) for k in METHODS}
        if len({q["n"] for q in methods.values()}) != 1:
            raise ValueError("asymmetric comparison")
        passes[day] = methods
        deltas[day] = {k:gain(methods, k) for k in CONTROLS}
    def equal(x):
        return None if any(v is None for v in x) else math.fsum(x)/len(groups)
    mae = {k:equal([v[k]["mae_m"] for v in passes.values()]) for k in METHODS}
    diffs = {k:equal([v[k] for v in deltas.values()]) for k in CONTROLS}
    n = {d:v["gs"]["n"] for d,v in passes.items()}
    return dict(n=n, evaluated=sum(n.values()), by_pass=passes, gain_by_pass=deltas,
                equal_pass_mae_m=mae, equal_pass_gain_m=diffs)


def sensitivity(groups):
    branches = [(k,k,"common","point") for k in READINGS[1:]]
    branches.extend([(k,k,"common","point") for k in ("guard","strict_coverage","sparse","state","clean")])
    branches.extend([("fixed", "d40_m", "fixed", "point"),
                     ("fixed_edge", "d40_m", "fixed", "edge"),
                     ("disjoint", "d40_m", "common", "disjoint"),
                     ("segments", "d40_m", "common", "segments"),
                     ("guard_segments", "guard", "common", "segments"),
                     ("guard_confirmed", "guard", "common", "state_edge"),
                     ("clean_edge", "clean", "common", "edge"),
                     ("confirmed_state", "d40_m", "common", "state_edge")])
    def light(q):
        return {k:v for k,v in q.items() if k != "by_pass"}
    diagnostic = {key: light(total(groups, name, domain, sel)) for key, name, domain, sel in branches}
    for sel in ("point","edge"):
        grid = {}
        for i, d in enumerate((20, 40, 60)):
            results = [total(groups, f"pressure_{i}_{j}", select=sel) for j in range(17)]
            if any(r["n"] != results[0]["n"] for r in results):
                raise ValueError("moving pressure masks")
            grid[str(d)] = dict(n=results[0]["n"], gain_m={
                k:[r["equal_pass_gain_m"][k] for r in results] for k in CONTROLS})
        diagnostic["pressure_"+sel] = grid
    return diagnostic


def risk_set(rows):
    """Equal-pass, common-delivery service and bounded latent losses under R016."""
    def key(r):
        return r["day"], r["row"]
    def reading(v, status):
        return risk.Reading(None, status) if v is None else risk.Reading(v)
    plan = risk.e007_plan({key(r):r["texture_proxy"] for r in rows})
    ref = {key(r):reading(reference(r), quality(r)) for r in rows}
    def method(k):
        return {key(r):reading(estimate(r,k), r["status"] if r["status"] != "ok" else "no_aperture")
                for r in rows}
    out = {}
    for c in (10., 50., 100.):
        for k in CONTROLS:
            q = risk.compare(plan, ref, method(k), method("gs"), cap_m=c, penalty_m=c, k_per_pass=1)
            t = q["equal_pass"]
            entry = dict(service_m=t["service"]["gain_m"], latent_m=t["latent"]["gain_m"],
                         one_contaminated_per_pass_m=t["contaminated_gain_m"]["service"],
                         full_group_common_gain_m=t["strict_common_gain_m"])
            if c == 50.:
                entry.update(status=t["joint"],
                             by_proxy={a:dict(mass=v["mass"], contribution=v["contribution_m"])
                                       for a, v in q["strata"].items()})
            out[f"{k}_{int(c)}"] = entry
    return out


def combine(entries, observations):
    """Bind all 154 keys. Preserve each failure regardless of reference availability."""
    if len(entries) != 154 or len(observations) != 154:
        raise ValueError("whole external group required")
    rows = []
    for (binding, result), data in zip(entries, observations, strict=True):
        address = binding["position"]
        if (data["day"], data["row"]) != (address["date"], int(address["row"])):
            raise ValueError("wrong external key")
        if bool(result["estimands"]) != (result["status"] == "ok"):
            raise ValueError("failure state")
        r = dict(**data, utc=address["utc"], lon=float(address["lon_E"]), lat=float(address["lat_N"]),
                 status=result["status"], estimates=result["estimands"],
                 witness=result["sparse"]["comparison"], texture_proxy=result["h0_proxy"]["category"],
                 available={k:q["nominal40"] for k,q in result["native_support"].items()})
        r["reference"] = reference(r)
        for k in METHODS:
            r[k] = estimate(r, k)
        if len({r[k] is None for k in METHODS}) != 1:
            raise ValueError("method-specific failures")
        rows.append(r)
    for i, r in enumerate(rows):
        next_in = i+1 < len(rows) and r["day"] == rows[i+1]["day"]
        r["pair"] = edge(r, rows[i+1]) if next_in else "last"
        r["edge_ok"] = r["pair"] in ("candidate", "sensitivity")
    return rows


def trial_rows(rows):
    for i, r in enumerate(rows):
        q = r["estimates"].get("common", {}).get("gs", {})
        for k in METHODS:
            yield dict(id=f'{r["day"]}_{r["row"]}', method=k, status=r["status"], quality=quality(r),
                       geometry_check=r["witness"], proxy=r["texture_proxy"], state_ok=r["state_verified"],
                       coverage=q.get("n",0)/9409., native40=r["available"].get(k, False),
                       common40=q.get("nominal40",False), guard40=q.get("guard40",False),
                       prediction_m=r[k], residual_m=error(r,k), next_tier=r["pair"],
                       next_state=r["status_next"],
                       next_diff_error_m=(error(rows[i+1],k)-error(r,k) if r["edge_ok"] and
                                          error(r,k) is not None and error(rows[i+1],k) is not None else None))


def summarize(rows, robustness):
    groups = {day:list(g) for day,g in groupby(rows, key=lambda r:r["day"])}
    if tuple(groups) != DAYS or list(map(len, groups.values())) != [53, 53, 48]:
        raise ValueError("unequal roster")
    coverage = {}
    for day, g in groups.items():
        coverage[day] = dict(planned=len(g), states=dict(Counter(r["status"] for r in g)),
                             diagnostics=dict(Counter(x for r in g for x in r["issues"])),
                             states_verified=sum(r["state_verified"] for r in g),
                             pressure_delivered=sum(estimate(r,"gs","guard") is not None for r in g),
                             reference=dict(Counter(quality(r) for r in g)),
                             pair_tiers=dict(Counter(r["pair"] for r in g[:-1])),
                             pair_status=dict(Counter(str(r["status_next"]) for r in g[:-1])),
                             sparse=dict(Counter(r["witness"] for r in g)),
                             delivered=sum(r["gs"] is not None for r in g),
                             per_surface={k:sum(r["available"].get(k, False) for r in g) for k in METHODS})
    inputs = [{k:r[k] for k in ("day","row","lat","lon","reference","edge_ok","gs",*CONTROLS)} for r in rows]
    point, diff = total(groups), total(groups, select="edge")
    full = dict(point=total(groups,"guard"),difference=total(groups,"guard",select="edge"))
    candidates = {k:groups[k] for k in DAYS[1:]}
    two = dict(nominal=total(candidates,select="edge"),
               protected=total(candidates,"guard",select="edge"),
               protected_confirmed=total(candidates,"guard",select="state_edge"))
    risks = risk_set(rows)
    for k in CONTROLS:
        a, b = point["equal_pass_gain_m"][k], risks[k+"_50"]["full_group_common_gain_m"]
        if (a is None) != (b is None) or a is not None and abs(a-b)>1.e-8:
            raise ValueError("independent risk reduction")
    return dict(id="E007", n=154, possible_edges=151, verified_continuous_arc_pairs=0,
                coverage=coverage, point=point, difference=diff, protected=full,
                candidate_only=two, risk=risks,
                sensitivity=sensitivity(groups), uncertainty=robustness(inputs))
