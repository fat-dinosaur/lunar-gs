"""R062. Original public simulator only. Do not import the author verifier or score code."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
import hmac
from itertools import product
import json
from math import fsum
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

from bounds import CAP, D, H, S, W, chord, column, dyadic, hull, ideal, kernels, need


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/"06_实验与结果/replication/E018"
RECORD = ROOT/"06_实验与结果/records/E018"
ZIP = ROOT/"local/replication/E018/proofs18.zip"
PIN = "56e34fb08d9e1466ab65a636381addf5a63b8916064d601e93fe0d51a00b9f0f"
REV = "c4fa5ad36c18475ee3bbcad8be8d64f7d512b296"
KEYS = [f"{i:04}" for i in range(1, 9217)]
LEVELS = ("step", "mixed", "segments", "crater", "weak", "flat")
METHODS = ("direct", "lagrange6", "spline", "gs_box", "bspline_box", "gs_fit", "bspline_fit", "gs_mass")
INTERVALS = ("dual", "cone", "chord", "joint")
SCALE = 2**48


def digest(data):
    return sha256(data).hexdigest()


def binary(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode("ascii")


def unique(kv):
    d = dict(kv)
    need(len(d) == len(kv), "duplicate JSON field")
    return d


def obj(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def file_id(path):
    with path.open("rb") as f:
        h = sha256()
        while block := f.read(1 << 18):
            h.update(block)
        return h.hexdigest()


def seal():
    need(ZIP.resolve() == ZIP and ZIP.stat().st_size == 9924682 and file_id(ZIP) == PIN, "zip pin")
    release = obj(BASE/"reveal.json")
    cfg = obj(BASE/"input.json")
    master = bytes.fromhex(release["artificial_seed_hex"])
    receipt = obj(RECORD/"receipt.json")
    forecast = obj(BASE/"prediction.json")
    commit, lock = obj(BASE/"commitment.json"), obj(BASE/"freeze.json")
    need(len(master) == 32 and digest(master) == cfg["seed_sha256"] == commit["seed_sha256"]
         and file_id(BASE/"freeze.json") == commit["freeze"] and cfg["groups"] == commit["groups"] == 64
         and cfg["dev"] is forecast["dev"] is False, "seed")
    need(release["input_sha256"] == receipt["input"] == file_id(BASE/"input.json")
         and release["prediction_sha256"] == receipt["prediction"] == file_id(BASE/"prediction.json")
         and release["score_sha256"] == file_id(RECORD/"receipt.json")
         and release["table_sha256"] == file_id(BASE/"raw_tables/tables.json"), "seal")
    code = {}
    for rel, pin in lock["sources"].items():
        name = Path(rel)
        need(name.parts[0] in {"02_高斯泼溅学习", "04_月球数据", "05_算法代码", "06_实验与结果"}
             and ".." not in name.parts and file_id(ROOT/name) == pin, rel)
        if name.name in {"predict18.py", "chord18.py"}:
            code["code/"+name.name] = pin
        elif name.parent.name in {"psf_displacement", "psf_motion_cone", "psf_proposals", "psf_batch"} and name.name != "custody.py":
            code["code/"+name.parent.name+"/"+name.name] = pin
    job = dict(schema="E018.isolated.1", dev=False, groups=64, image_pin=cfg["image"], prediction=code)
    need(digest(binary(job)) == cfg["job"] == forecast["job_sha256"]
         and cfg["image"] == forecast["image_sha256"] and list(forecast["predictions"]) == KEYS, "job")
    return master, cfg, receipt["files"], forecast["predictions"]


def requests(master, cfg):
    # The public generator is used for forward data only. No custody or prediction modules.
    sys.path.insert(0, str(ROOT/"04_月球数据"))
    from psf_pairs import generate
    sys.path.pop(0)
    need(Path(sys.modules["psf_pairs"].__file__).resolve() == ROOT/"04_月球数据/psf_pairs/__init__.py",
         "generator origin")
    rank, worlds, obs = {}, sha256(), {}
    layout = list(product(LEVELS, (-1/64, 1/64, -1/8, 1/8, -3/8, 3/8), (2.**-28, 2.**-10)))
    worst, dev, max_budget, samples_seen = F(0), 0, F(0), 0
    smallest, largest = SCALE, -SCALE
    for g in range(64):
        models = {}
        scenes = generate(master, g)
        need(len(scenes) == 72, "group length")
        for case, row in enumerate(scenes):
            scene = {k: x.tolist() if hasattr(x, "tolist") else x for k, x in row.items()}
            worlds.update(binary(dict(group=g, case=case, **scene)))
            name, d, eps = layout[case]
            need((row["level"], row["d"], row["eps"]) == (name, d, eps), "layout")
            profile = row["metadata"]["scene"]
            amp = sum(abs(x[0]) for x in profile["modes"])
            need(all(amp <= x <= 2**18-amp for x in profile["values262144"]), "radiance")
            e = int(SCALE*eps)
            y, z = scene["y"], scene["z"]
            for frame, noise in zip(("y", "z"), row["metadata"]["noise4096"], strict=True):
                x, clean = (dyadic(scene[k], SCALE) for k in (frame, "ideal_"+frame))
                phase = 0 if frame == "y" else int(64*d)
                model_id = binary(profile), phase
                if model_id not in models:
                    models[model_id] = ideal(profile, phase)
                smallest, largest = min(smallest, *x), max(largest, *x)
                for a, b, eta, exact in zip(x, clean, noise, models[model_id], strict=True):
                    need(abs(eta) <= 3072 and (a-b)*4096 == e*eta, "noise")
                    worst = max(worst, F(abs(a-b), e))
                    dev = max(dev, abs(b*(W//SCALE)-exact))
                    high = abs(a*(W//SCALE)-exact) + (W >> 34)
                    need(high < e*(W//SCALE), "continuous reference outside noise budget")
                    max_budget = max(max_budget, F(high, e*(W//SCALE)))
                    samples_seen += 1
            obs[g, case] = y, z, eps, d, name
            for m in (4, 8):
                code = hmac.new(master, b"E018/psf_batch/v1/formal/64/"+bytes([g, case, m]), sha256)
                rank[code.digest()] = (g, case, m)
    need(len(rank) == 9216, "rank tie")
    index, payload, lookup, mapping = sha256(), sha256(), {}, {}
    for key, h in zip(KEYS, sorted(rank), strict=True):
        g, case, m = rank[h]
        y, z, eps, d, level = obs[g, case]
        n = 2*m+1
        samples = y[8-m:9+m]+z[8-m:9+m]
        index.update(struct.pack("<HB", int(key), n))
        raw = struct.pack("<"+"d"*(2*n+1), *samples, eps)
        payload.update(raw)
        mapping[key] = dict(group=g, case=case, m=m)
        lookup[key] = (digest(raw), samples, dict(key=key, group=g, case=case, m=m, level=level, eps=eps, d=d))
    image = digest(binary({"dev": False, "index.bin": index.hexdigest(), "requests.bin": payload.hexdigest()}))
    files = {"seed.bin": digest(master), "worlds.jsonl": worlds.hexdigest(), "mapping.json": digest(binary(mapping))}
    truth = digest(binary(dict(version="E018/psf_batch/v1", dev=False, group_count=64, image_pin=image, files=files)))
    need(cfg["image"] == image and cfg["private"] == truth, "generated manifests")
    return lookup, dict(max_noise_fraction=float(worst), image=image, private=truth, job=cfg["job"],
                        checked_observations=samples_seen, observations_range=[smallest/SCALE, largest/SCALE],
                        max_continuous_budget_upper=float(max_budget), max_ideal_difference=dev/W)


def archive(lookup, pins):
    lock, seen, h = obj(BASE/"proofs.json"), {}, sha256()
    with ZipFile(ZIP) as zip_file:
        need(zip_file.namelist() == ["predictions.jsonl"] and lock["zip_sha256"] == PIN
             and lock["bytes"] == ZIP.stat().st_size and lock["rows"] == 9216
             and zip_file.infolist()[0].file_size == lock["jsonl_bytes"] == 27243845, "payload")
        with zip_file.open("predictions.jsonl") as f:
            for key, line in zip(KEYS, f, strict=True):
                h.update(line)
                doc = json.loads(line, object_pairs_hook=unique)
                inp, samples, labels = lookup[key]
                need(binary(doc) == line and pins[key] == digest(line) == seen.setdefault(inp, pins[key])
                     and set(doc) == {"input_sha256", "v"} and doc["input_sha256"] == inp, key)
                out = doc["v"]
                need(set(out) == {"dual", "chord", "cone", "proposals"}, key)
                yield key, samples, labels, out
    need(h.hexdigest() == lock["jsonl_sha256"], "JSONL digest")


class Dual:
    def __init__(self):
        self.counts, self.status, self.distinct = Counter(), Counter(), set()
        self.extremes, self.worst = Counter(), None
        self.stream = sha256()

    def check(self, key, v, eps, cert, truth_tick=None):
        need(set(cert) == {"cuts", "lp_calls", "endpoint_evals", "version", "interval", "status"}
             and cert["version"] == "E018.displacement.1", key+" schema")
        cuts, used, calls = cert["cuts"], cert["endpoint_evals"], cert["lp_calls"]
        need(type(cuts) is list and type(used) is type(calls) is int and len(cuts) <= calls <= 24
             and sum(len(t["ticks"]) for t in cuts) <= used <= 512, key+" budget")
        self.counts.update(requests=1, columns=len(cuts), lp_cap=int(calls == 24),
                           eval_cap=int(used == 512), near_eval_cap=int(used >= 511))
        self.status[cert["status"]] += 1
        segments = []
        fronts = [-1024, 1024]
        for j, cut in enumerate(cuts):
            need(set(cut) == {"column", "ticks"}, key+" columns")
            c, t = cut["column"], cut["ticks"]
            mass, margins, sums = column(c, t, v, eps)
            self.counts.update(entries=len(c), nonzero=sum(x != 0 for x in c), ticks=len(t),
                               segments=len(t)-1, mass_cap=int(mass == CAP))
            self.extremes["mass"] = max(self.extremes["mass"], mass)
            self.extremes["abs_entry"] = max(self.extremes["abs_entry"], *map(abs, c))
            self.extremes["positive_sum"] = max(self.extremes["positive_sum"], *sums)
            self.stream.update(binary([key, j, t, mass, sums, margins]))
            need(fronts[0] <= t[0] < t[-1] <= fronts[1], "overlap")
            if t[0] == fronts[0]:
                fronts[0] = t[-1]
            elif t[-1] == fronts[1]:
                fronts[1] = t[0]
            else:
                raise ValueError(key+" detached cut")
            segments.extend(zip(t, t[1:]))
            score = F(min(margins), mass*mass*2**56)
            if self.worst is None or score < self.worst[0]:
                ix = margins.index(min(margins))
                self.worst = score, dict(key=key, column0=j, segment0=ix, ticks=t[ix:ix+2],
                                        mass=mass, endpoint_sums=sums[ix:ix+2],
                                        numerator=min(margins), denominator=mass*mass*2**56,
                                        normalized=float(score))
        if truth_tick is not None:
            need(not any(l <= truth_tick <= r for l, r in segments), "closed cut contains truth")
        status, ends = hull(segments)
        need(status == cert["status"] != "conflict" and ends == cert["interval"]
             and ends == [x/D for x in fronts], key+" inconsistent hull")
        return ends

    def report(self):
        return dict(counts=dict(self.counts), status=dict(self.status), maxima=dict(self.extremes),
                    thinnest=self.worst[1], proof_trace_sha256=self.stream.hexdigest(),
                    distinct_inputs=len(self.distinct))


def literal(c, tick):
    """Unvectorized positive part on the integer grid, for the tightest result and tests."""
    table, n = kernels()[0].tolist(), len(c)//2
    radius, mid = n//2+9, len(table)//2
    centers = [i*D+offset for offset in (0, tick) for i in range(-(n//2), n//2+1)]
    result = 0
    for j in range(-radius*H, radius*H+1):
        u = (D//H)*j
        result += max(0, sum(w*table[mid+u-x] for x, w in zip(centers, c, strict=True)
                             if abs(u-x) <= mid))
    return result


def thin_check(detail, lookup):
    key = detail["key"]
    with ZipFile(ZIP) as z, z.open("predictions.jsonl") as f:
        for i, raw in enumerate(f, 1):
            if i == int(key):
                break
    cut = json.loads(raw)["v"]["dual"]["cuts"][detail["column0"]]
    c = cut["column"]
    left, right = detail["ticks"]
    totals = [literal(c, d) for d in (left, right)]
    need(totals == detail["endpoint_sums"], "scalar sum")
    _, samples, tag = lookup[key]
    a = sum(abs(x) for x in c[:len(c)//2])
    b = sum(abs(x) for x in c[len(c)//2:])
    m = a+b
    data = sum(F(x)*w for x, w in zip(samples, c, strict=True))/m
    kernel = F(max(totals), H*S*m)
    spatial = F(2*(tag["m"]+9), S)+F(1, 2**56)+F(9, 32*H*H)
    bend = F(9*a*b*(right-left)**2, 32*m*m*D*D)
    gap = data-F(tag["eps"])-kernel-spatial-bend
    need(gap == F(detail["numerator"], detail["denominator"]) > 0, "scalar margin")
    detail.update(tag=tag, scalar_check=True, data=float(data), support=float(kernel),
                  spatial=float(spatial), bend=float(bend))


def open_table(files):
    home = BASE/"raw_tables"
    parts = obj(home/"tables.json")["requests.csv"]
    h, table = sha256(), {}
    header = None
    for i, item in enumerate(parts["parts"], 1):
        name = f"requests_{i:02}.csv"
        buf = (home/name).read_bytes()
        need(item["name"] == name and digest(buf) == item["sha256"]
             and buf.count(b"\n") == item["rows"]+1 and buf.endswith(b"\n"), name)
        first, rows = buf.split(b"\n", 1)
        if header is None:
            header = first.split(b",")
            need(len(header) == len(set(header)) == 57, "header")
            h.update(first+b"\n")
        need(first.split(b",") == header, name)
        h.update(rows)
        for r in rows.splitlines():
            key = r[:4].decode("ascii")
            need(key not in table, "repeated key")
            table[key] = r
    need(len(table) == parts["rows"] == 9216 and sorted(table) == KEYS
         and h.hexdigest() == parts["sha256"] == files["requests.csv"], "request parts")
    return table, [s.decode("ascii") for s in header]


def intersection(bounds):
    lo = max(pair[0] for pair in bounds)
    hi = min(pair[1] for pair in bounds)
    need(-.5 <= lo <= hi <= .5, "empty intersection")
    return [lo, hi]


def clamp(x, l, r):
    return float(sorted([l, r, x])[1])


def combine(labels, bounds, proposals):
    row = labels.copy()
    d = row["d"]
    intervals = [*bounds, intersection(bounds)]
    for k, (l, r) in zip(INTERVALS, intervals, strict=True):
        need(-.5 <= l <= d <= r <= .5 and (row["level"] != "flat" or r-l == 1.), k)
        row[k+"_lo"], row[k+"_hi"] = l, r
    lo, hi = intervals[-1]
    a = clamp(0., lo, hi)
    mid = (lo+hi)/2
    need(a*d >= 0 and abs(a) <= abs(d) and 2*F(mid) == F(lo)+F(hi), "direction/midpoint")
    row.update(near=a, mid=mid)
    need(set(proposals) == set(METHODS), "point methods")
    for k in METHODS:
        p = proposals[k]
        x, status = p["estimate"], p["status"]
        need(set(p) == {"estimate", "status"} and type(x) is float and -.5 <= x <= .5
             and status in {"weak_gradient", "ok", "ambiguous", "flat", "numerical_failure",
                            "collocation_failed"}, k)
        project, first, second = clamp(x, lo, hi), clamp(x, 0., a), clamp(x, 0., 2*a)
        need(abs(F(d)-F(project)) <= abs(F(d)-F(x)) and
             max(abs(F(d)-F(first)), abs(F(d)-F(second))) <= abs(F(d)), k+" protection")
        row.update({k+"_status": status, k: x, k+"_p": project, k+"_s1": first, k+"_s2": second})
    return row


def votes(g, entries):
    need(len(entries) == 24 and all(r["group"] == g for r in entries), "primary group")
    # Work with totals until publication. All input floats are represented exactly.
    zero = sum(abs(F(r["d"])) for r in entries)
    need(zero == 24*F(11, 64), "primary denominator")
    w = {k: sum(F(r[k+"_hi"])-F(r[k+"_lo"]) for r in entries) for k in INTERVALS}
    controls = ("direct_p", "spline_p", "lagrange6_p", "bspline_fit_p", "mid")
    err = {k: sum(abs(F(r[k])-F(r["d"])) for r in entries) for k in ("near", "gs_fit_p", *controls)}
    cnt = sum(r["joint_lo"] > 0 or r["joint_hi"] < 0 for r in entries)
    width_diff = {k+"_minus_joint": w[k]-w["joint"] for k in INTERVALS[:-1]}
    err_diff = {k+"_minus_gs_fit_p": err[k]-err["gs_fit_p"] for k in controls}
    result = dict(group=g, directions=cnt,
                  H1=int(cnt >= 18 and w["joint"] <= 3 and 2*err["near"] < zero),
                  H2=int(1000*min(width_diff.values()) >= 24),
                  H3=int(1000*min(err_diff.values()) >= 24))
    values = dict(joint_width=w["joint"], near_mae=err["near"], gs_fit_p_mae=err["gs_fit_p"],
                  **width_diff, **err_diff)
    result.update({k: float(v/24) for k, v in values.items()})
    return result


def main_test(primary, files):
    rows = [votes(g, primary[g]) for g in range(64)]
    counts = {k: sum(r[k] for r in rows) for k in ("H1", "H2", "H3")}
    passed = {k: v >= 48 for k, v in counts.items()}
    report = obj(RECORD/"summary.json")
    need(file_id(RECORD/"summary.json") == files["summary.json"]
         and counts == report["votes"] and passed == report["passed"]
         and report["successful_hard_checks"] == report["n"] == 9216, "decision")
    for name in ("trials", "groups"):
        path = RECORD/(name+".csv")
        need(file_id(path) == files["groups.csv"], name)
        with path.open(encoding="ascii", newline="") as f:
            for actual, rebuilt in zip(csv.DictReader(f), rows, strict=True):
                need(actual == {k: str(v) for k, v in rebuilt.items()}, name+" "+str(rebuilt["group"]))
    out = {}
    for k in INTERVALS:
        pops = [r for group in primary.values() for r in group]
        mean_width = fsum(r[k+"_hi"]-r[k+"_lo"] for r in pops)/len(pops)
        directions = sum(r[k+"_lo"] > 0 or r[k+"_hi"] < 0 for r in pops)
        ref = report["strata"]["primary"]["intervals"][k]
        need(mean_width == ref["mean"] and directions == ref["directions"], "primary "+k)
        out[k] = dict(mean_width=mean_width, directions=directions)
        if k == "joint":
            continue
        narrower = changed_direction = groups = 0
        benefit = F(0)
        for records in primary.values():
            group_gain = F(0)
            for row in records:
                l, h = intersection([(row[m+"_lo"], row[m+"_hi"]) for m in INTERVALS[:3] if m != k])
                better = (F(h)-F(l)) - (F(row["joint_hi"])-F(row["joint_lo"]))
                group_gain += better
                narrower += int(better > 0)
                changed_direction += int(l <= 0 <= h and row["near"] != 0)
            groups += int(1000*group_gain >= 24)
            benefit += group_gain
        out[k].update(removal_width_gain=float(benefit/1536), removal_groups_ge_001=groups,
                      removal_narrower=narrower, removal_new_signs=changed_direction)
    return dict(votes=counts, passed=passed, primary_intervals=out,
                group_fields=sum(map(len, rows)), requests=1536)


def run():
    from bounds import cone
    master, cfg, files, pins = seal()
    lookup, meta = requests(master, cfg)
    rows, header = open_table(files)
    need(list(rows) == sorted(KEYS, key=lambda k: tuple(lookup[k][2][x] for x in ("group", "case", "m"))),
         "request sort order")
    print("restored input and mapping", file=sys.stderr)
    checker = Dual()
    primary = defaultdict(list)
    for i, (key, samples, labels, out) in enumerate(archive(lookup, pins), 1):
        try:
            v = dyadic(samples, SCALE)
            eps = int(labels["eps"]*SCALE)
            checker.distinct.add(lookup[key][0])
            dual = checker.check(key, v, eps, out["dual"], int(labels["d"]*D))
            chord_hull = chord(v, eps)
            cone_hull = cone(v, eps)
            need(chord_hull == out["chord"], ("chord", chord_hull, out["chord"]))
            need(cone_hull == out["cone"], ("cone", cone_hull, out["cone"]))
            r = combine(labels, (dual, cone_hull, chord_hull), out["proposals"])
            need(set(r) == set(header), "fields")
            actual = rows.pop(key).decode("ascii").split(",")
            for field, cell in zip(header, actual, strict=True):
                need(str(r[field]) == cell, (field, r[field], cell))
            if r["m"] == 8 and r["eps"] == 2**-10 and r["level"] in LEVELS[:4]:
                primary[r["group"]].append(r)
        except Exception as err:
            raise ValueError("anonymous ID "+key) from err
        if i % 1024 == 0:
            print("verified", i, "requests", checker.counts["segments"], "segments", file=sys.stderr)
    need(not rows, "unscored rows")
    thin_check(checker.worst[1], lookup)
    summary = main_test(primary, files)
    return dict(revision=REV, zip_sha256=PIN, manifests=meta, kernel=kernels()[2], dual=checker.report(),
                request_cells=len(KEYS)*len(header), request_sha256=files["requests.csv"],
                methods=len(METHODS), checks_per_action=len(KEYS)*len(METHODS), primary=summary)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
