"""R039: fail-closed checks on seven scoring CSVs. Never search the input directory."""
import csv
import hashlib
import io
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

REV = "afeaaec205b59a64d27bdb63b2d9d66a6ad229be"
ROOT = Path(__file__).resolve().parent
PREFIX = "06_实验与结果/replication/E010/"
PINS = {"input.json": "515cb971110bc2c31059711d327ba7fd3700c4857ed26bb0cae92459ea41e597",
        "prediction.json": "a0b94d410d712b24739f6d1b99c7befa60b312dfb12e81bd8eea75c2f44a2743"}
ANGLES = ("0", "37", "90")
KINDS = ("null", "weak", "pit")
STARTS = ("zero", "plus", "minus")
PHASES = ("0.125", "0.5", "0.875", "1.5")
FIT = ("gs", "normalized", "inverse", "joint", "line")
BASE = ("always_zero", "keep_init")
SIDES = ("plane", "pit")
SCENE = "seed angle_deg kind flat_id pit_id"
CASE = "n n_inner n_valid center_m true_center_m depth_m true_depth_m rms_m centered_rms_m mae_m rmse_m inner_mae_m update_rms_m image_pair_rms fitted_rms prediction_sha256"
PAIR = "mean_mae_m worst_mae_m mean_rmse_m diff_center_m diff_depth_m true_diff_depth_m diff_rms_m true_diff_rms_m diff_mae_m response"
HEADERS = {
    "physical": "image_change_rms derivative_max hit_max_m",
    "cases": "method init init_sha256 equal_images side image_sha256 " + CASE,
    "pairs": "method init init_sha256 equal_images lower_mae_m lower_rmse_m " + PAIR,
    "phase_cases": "method init phase equal_images side " + CASE,
    "phase_pairs": "method init phase equal_images " + PAIR,
    "phase_contrasts": "method init side integer_shift_rms_m rms_125_500_m rms_500_875_m rms_125_875_m max_noninteger_rms_m distinguishable",
    "signed_initial": "method side half_span_rms_m"
}
SIZES = dict(physical=864, cases=32832, pairs=16416, phase_cases=2304, phase_pairs=1152,
             phase_contrasts=576, signed_initial=10944)
TOL = 1e-10  # consistency checks only, never used for decisions


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(x):
    need(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), "digest format")
    return x


def show(path):
    return subprocess.check_output(["git", "--no-replace-objects", "show", "--no-textconv",
                                    "--no-ext-diff", REV + ":" + path], cwd=ROOT)


def registry():
    data = {n: show(PREFIX+n) for n in (*PINS, "draw.json", "prediction.sha256")}
    for name, pin in PINS.items():
        need(digest(data[name]) == pin, name)
    need(data["prediction.sha256"].decode().strip() == PINS["prediction.json"], "prediction pin")
    draw, inputs, pred = (json.loads(data[n]) for n in ("draw.json", "input.json", "prediction.json"))
    job = pred["job"]
    need(draw["study"] == "E010" and (draw["seeds"], draw["pairs"], draw["inputs"]) == (96, 864, 1728)
         and sha(draw["master_sha256"]) == inputs["master_sha256"], "input declaration")
    need(job["input_sha256"] == PINS["input.json"] and job["mode"] == inputs["mode"] == "formal"
         and inputs["count"] == job["count"] == len(pred["cases"]) == 1728 and pred["fits"] == 24192,
         "manifest references")
    conf = job["configuration"]
    expected = dict(backend="cpu", extra_horizontal=[.125, .875, 1.5], half_angle_deg=16,
                    initial=list(STARTS), main_intercept=.5, methods=list(FIT), seeds_formal=96,
                    spacing_m=1.5, steps=40, threads=1)
    need(all(conf[k] == v for k, v in expected.items()), "fit configuration")
    need(sum((i*i+j*j)*conf["spacing_m"]**2 <= 12**2
             for i, j in product(range(-8, 9), repeat=2)) == 197, "center disk")
    ids = {f"{i:04d}" for i in range(1, 1729)}
    need(set(inputs["inputs"]) == ids == {r["key"] for r in pred["cases"]}, "receipt IDs")
    receipts = Counter(sha(r["receipt_sha256"]) for r in pred["cases"])
    need(len(receipts) == 1728 and all(r["status"] == "ok" for r in pred["cases"]), "receipt status")
    rows = inputs["inputs"]
    arrays = {idx: r["arrays"] for idx, r in rows.items()}
    for r in arrays.values():
        need(set(r) == {"image", "slopes", "spacing_m"} and all(sha(t) for t in r.values()), "arrays")
    need(len({r["spacing_m"] for r in arrays.values()}) == 1, "spacing")
    files = {key: sha(r["file_sha256"]) for key, r in rows.items()}
    report = dict(revision=REV, pinned=PINS, draw_sha256=digest(data["draw.json"]),
                  protocol_sha256=digest(show("06_实验与结果/protocols/E010_实施.md")),
                  master_commitment=draw["master_sha256"], ledger_commitment=sha(inputs["ledger_sha256"]),
                  receipt_count=len(receipts), declared_fits=pred["fits"])
    return arrays, files, report


def methods(angle):
    return (FIT if angle == "0" else FIT[:-1]) + BASE


def table(path, name):
    need(not path.is_symlink() and path.is_file(), "expected regular file " + name)
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    need(reader.fieldnames == (SCENE + " " + HEADERS[name]).split(), name+" columns")
    records = {}
    for n, row in enumerate(reader, 2):
        where = f"{name}:{n}"
        need(None not in row and None not in row.values(), where)
        a = row["angle_deg"]
        key = (row["seed"], a, row["kind"])
        if name != "physical":
            m = row["method"]
            need(m in methods(a), where)
            if name.startswith("phase"):
                need(m == "gs" and a == "0" and row["init"] == "zero", where)
                if "phase" in row:
                    need(row["phase"] in PHASES, where)
                    key += (row["phase"],)
            else:
                key += (m,)
                if "init" in row:
                    need(row["init"] in STARTS, where)
                    key += (row["init"],)
            if "side" in row:
                need(row["side"] in SIDES, where)
                key += (row["side"],)
        for col in HEADERS[name].split():
            v = row[col]
            if col in ("init", "method", "side", "phase"):
                continue
            if col.endswith("_sha256"):
                sha(v)
            elif col in ("distinguishable", "equal_images"):
                need(v in ("True", "False"), where)
            elif ((col in ("n_valid", "fitted_rms") and row["method"] in BASE)
                  or (col.startswith("lower_") and row["kind"] != "null")):
                need(v == "", where+" unexpected populated field")
            else:
                need(math.isfinite(float(v)), where+" "+col)
                if col not in ("center_m", "true_center_m", "depth_m", "true_depth_m", "diff_center_m",
                               "diff_depth_m", "true_diff_depth_m", "response"):
                    need(float(v) >= 0, where+" negative "+col)
        need(key not in records, where+" duplicate")
        records[key] = row
    need(len(records) == SIZES[name], name+" row count")
    return records, dict(rows=len(records), sha256=digest(data))


def f(row, col):
    return float(row[col])


def bind(mapping, key, value, label):
    need(mapping.setdefault(key, value) == value, label)


def align(tables, arrays, files):
    phy = tables["physical"]
    seeds = sorted({k[0] for k in phy}, key=int)
    need(len(seeds) == len(set(map(int, seeds))) == 96 and 1701 not in set(map(int, seeds)), "seeds")
    need(set(phy) == set(product(seeds, ANGLES, KINDS)), "design")
    roles, slopes = {}, {}
    for key, r in phy.items():
        flat, pit = r["flat_id"], r["pit_id"]
        eq = key[2] == "null"
        for side, j in zip(SIDES, (flat, pit), strict=True):
            need(j not in roles and j in arrays, "reused or unknown input")
            roles[j] = key, side
            bind(slopes, key[1], arrays[j]["slopes"], "slope vs angle")
        need((arrays[flat]["image"] == arrays[pit]["image"]) == eq == (files[flat] == files[pit]),
             "anonymous pair identity")
        for col in ("image_change_rms", "derivative_max"):
            need((f(r, col) == 0) == eq, "null physical constraint")
    need(roles.keys() == arrays.keys() and len(set(slopes.values())) == 3, "coverage")
    for name, pairs in tables.items():
        for key, r in pairs.items():
            scene = phy[key[:3]]
            need(all(r[k] == scene[k] for k in SCENE.split()), name+" swapped or wrong scene")
            if "equal_images" in r:
                need((r["equal_images"] == "True") == (r["kind"] == "null"), name+" equality")
    image, init = {}, {}
    for r in tables["cases"].values():
        idx = r["flat_id" if r["side"] == "plane" else "pit_id"]
        bind(image, idx, r["image_sha256"], "image ID")
        bind(init, r["init"], r["init_sha256"], "init ID")
    need(len(set(init.values())) == 3 and image.keys() == roles.keys(), "init or image coverage")
    for r in tables["pairs"].values():
        need(init[r["init"]] == r["init_sha256"], "pair init")
    # A partition match can test repeated images, not the underlying byte serialization.
    def classes(mapping):
        d = defaultdict(set)
        for key, item in mapping.items():
            d[item].add(key)
        return {frozenset(g) for g in d.values()}
    published = {k: row["image"] for k, row in arrays.items()}
    groups = classes(published)
    need(groups == classes(image) == classes(files) and Counter(map(len, groups)) == {1: 1152, 2: 288},
         "image partitions")
    return seeds, init, dict(input_ids=len(roles), unique_images=len(groups), doubletons=288,
                             image_hash_exact=sum(image[k] == published[k] for k in roles),
                             image_hash_overlap=len(set(image.values()) & set(published.values())),
                             unique_slopes=len(set(slopes.values())), partition_match=True)


class Checks:
    def __init__(self):
        self.calls = Counter()
        self.residual = defaultdict(float)

    def near(self, tag, x, y):
        self.calls[tag] += 1
        delta = abs(x-y)
        self.residual[tag] = max(self.residual[tag], delta)
        need(math.isclose(x, y, abs_tol=TOL, rel_tol=TOL), (tag, x, y))

    def triangle(self, x, y, d, tag):
        self.calls[tag] += 1
        need(abs(x-y)-TOL <= d <= x+y+TOL, (tag, x, y, d))

    def norm(self, left, right, distance, tag):
        for col in ("rms_m", "rmse_m", "update_rms_m"):
            self.triangle(f(left, col), f(right, col), distance, tag)
        for col in ("mae_m", "centered_rms_m"):
            need(abs(f(left, col)-f(right, col)) <= distance+TOL, tag+" lower bound")
        need(abs(f(left, "center_m")-f(right, "center_m")) <= math.sqrt(197)*distance+TOL, tag+" center")


def truth_check(t, init, check):
    cases, pairs = t["cases"], t["pairs"]
    # The common target is inferred from the fixed zero predictor, never from a solver fit.
    anchor = next(r for r in cases.values() if r["method"] == "always_zero" and r["side"] == "pit")
    target = {k: f(anchor, k) for k in ("mae_m", "rmse_m", "true_depth_m", "inner_mae_m")}
    need(0 < target["mae_m"] <= target["rmse_m"] and target["true_depth_m"] > 0, "target")
    projection, scored = {}, {}
    valid = Counter()
    for name in ("cases", "phase_cases"):
        for key, r in t[name].items():
            is_pit = r["side"] == "pit"
            need(r["n"] == "197" and int(r["n_inner"]) >= 197, "center mask")
            if r["method"] in FIT:
                valid[(r["angle_deg"], r["n_valid"])] += 1
                need(int(r["n_inner"]) <= int(r["n_valid"]) <= 57**2, "fit mask")
            need(f(r, "true_center_m") == (-2 if is_pit else 0) and
                 f(r, "true_depth_m") == (target["true_depth_m"] if is_pit else 0), "truth side")
            h = r["prediction_sha256"]
            bind(projection, h, tuple(r[v] for v in ("rms_m", "centered_rms_m", "center_m", "depth_m")),
                 "same prediction different geometry")
            bind(scored, (h, r["side"]), tuple(r[v] for v in ("mae_m", "rmse_m", "inner_mae_m")),
                 "same prediction and truth different score")
            rms, rmse = f(r, "rms_m"), f(r, "rmse_m")
            need(f(r, "centered_rms_m") <= rms+TOL and f(r, "mae_m") <= rmse+TOL and
                 abs(f(r, "center_m")) <= math.sqrt(197)*rms+TOL and
                 abs(f(r, "center_m")-f(r, "true_center_m")) <= math.sqrt(197)*rmse+TOL, "norm")
            if not is_pit:
                check.near("flat_rmse", rms, rmse)
            if r["method"] == "always_zero":
                need(h == init["zero"] and rms == 0 and f(r, "depth_m") == 0, "nonzero baseline")
                for col in ("mae_m", "rmse_m", "inner_mae_m"):
                    check.near("zero_error", f(r, col), target[col] if is_pit else 0)
            if r["method"] == "keep_init":
                need(h == init[r["init"]] and f(r, "update_rms_m") == 0, "wrong retained init")
            start = cases[key[:3]+("keep_init", r["init"], r["side"])]
            check.triangle(rms, f(start, "rms_m"), f(r, "update_rms_m"), "update_distance")
            if r["init"] == "zero":
                check.near("zero_update", f(r, "update_rms_m"), rms)
    for s in t["physical"]:
        for side in SIDES:
            plus, minus = (cases[s+("keep_init", i, side)] for i in STARTS[1:])
            for col in ("center_m", "depth_m"):
                check.near("opposite_start", f(plus, col), -f(minus, col))
            check.near("opposite_start", f(plus, "rms_m"), f(minus, "rms_m"))
            power = target["rmse_m"]**2 if side == "pit" else 0.
            check.near("parallelogram", f(plus, "rmse_m")**2+f(minus, "rmse_m")**2,
                       2*(power+f(plus, "rms_m")**2))
    for name, peer in (("phase_cases", cases), ("phase_pairs", pairs)):
        for k, r in t[name].items():
            if k[3] == "0.5":
                q = peer[k[:3]+("gs", "zero")+k[4:]]
                need(all(q[col] == v for col, v in r.items() if col != "phase"), "default phase mismatch")
    return target, dict(prediction_hashes=len(projection), n_inner=sorted({r["n_inner"] for r in cases.values()}),
                        n_valid_by_angle=sorted({a+":"+n for a, n in valid}))


def pair_check(t, target, check):
    R, L = target["rmse_m"], target["mae_m"]
    nulls = Counter()
    margins = defaultdict(list)
    bounds = defaultdict(list)
    for name, left in (("pairs", "cases"), ("phase_pairs", "phase_cases")):
        for key, r in t[name].items():
            x, y = (t[left][key+(side,)] for side in SIDES)
            for col in ("center_m", "depth_m"):
                check.near("side_difference", f(r, "diff_"+col), f(y, col)-f(x, col))
            check.near("depth_target", f(r, "true_diff_depth_m"), target["true_depth_m"])
            check.near("rms_target", f(r, "true_diff_rms_m"), R)
            for col in ("mae_m", "rmse_m"):
                check.near("two_side_mean", f(r, "mean_"+col), (f(y, col)+f(x, col))/2)
            check.near("two_side_worst", f(r, "worst_mae_m"), max(f(x, "mae_m"), f(y, "mae_m")))
            X, Y = f(x, "rms_m"), f(y, "rms_m")
            D, response = f(r, "diff_rms_m"), f(r, "response")
            check.triangle(X, Y, D, "prediction_distance")
            need(abs(f(r, "diff_center_m")) <= math.sqrt(197)*D+TOL, "center/distance")
            # p=y-x, d=truth. Recover <y,d> from single-pit RMSE, then bound <x,d>.
            yd = (Y*Y + R*R - f(y, "rmse_m")**2)/2
            lo, hi = yd/(R*R)-X/R, yd/(R*R)+X/R
            need(lo-TOL <= response <= hi+TOL and abs(response)*R <= D+TOL, "response bound")
            if name == "pairs" and key[3:] == ("gs", "zero"):
                bounds[r["kind"]].append((lo, hi))
            # Gram PSD is necessary even when scalar RMS inequalities alone hold.
            xd = yd-response*R*R
            xy = (X*X+Y*Y-D*D)/2
            gram = X*X*Y*Y*R*R + 2*xy*xd*yd - (X*yd)**2 - (Y*xd)**2 - (R*xy)**2
            need(gram >= -TOL and abs(yd) <= Y*R+TOL, "Gram consistency")
            error2 = D*D+R*R-2*response*R*R
            need(f(r, "diff_mae_m")**2 <= error2+TOL, "paired error")
            check.triangle(f(y, "mae_m"), f(x, "mae_m"), f(r, "diff_mae_m"), "paired_mae")
            check.triangle(f(y, "rmse_m"), f(x, "rmse_m"), math.sqrt(max(0., error2)), "paired_rmse")
            same = x["prediction_sha256"] == y["prediction_sha256"]
            if same:
                need(D == 0 and response == 0, "same solution response")
                check.near("same_solution_mae", f(r, "diff_mae_m"), L)
            if key[2] == "null":
                need(same, "null prediction differs")
                nulls[name] += 1
                for col, distance in (("mae_m", L), ("rmse_m", R)):
                    if name == "pairs":
                        check.near("null_lower", f(r, "lower_"+col), distance/2)
                    slack = f(r, "mean_"+col)-distance/2
                    need(slack >= -TOL, "null structural bound")
                    margins[col].append(slack)
    return dict(null_pairs=dict(nulls), null_min_slack_m={k:min(v) for k,v in margins.items()},
                gs_zero_response_envelopes={k:dict(n=len(v), minimum_lower=min(a for a,b in v),
                                              maximum_upper=max(b for a,b in v)) for k,v in bounds.items()})


def repeats(t, check):
    signed = t["signed_initial"]
    cases = t["cases"]
    for k, row in signed.items():
        s, method, side = k[:3], k[3], k[4]
        plus, minus = (cases[s+(method, start, side)] for start in ("plus", "minus"))
        dist = 2*f(row, "half_span_rms_m")
        for col in ("rms_m", "rmse_m"):
            check.triangle(f(plus, col), f(minus, col), dist, "signed_span")
        for col in ("centered_rms_m", "mae_m"):
            need(abs(f(plus, col)-f(minus, col)) <= dist+TOL, "signed distance")
        need(abs(f(plus, "center_m")-f(minus, "center_m")) <= math.sqrt(197)*dist+TOL, "signed center")
        start_dist = 2*f(cases[s+("keep_init", "plus", side)], "rms_m")
        need(abs(start_dist-dist) <= f(plus, "update_rms_m")+f(minus, "update_rms_m")+TOL, "start bound")
        if method in BASE:
            check.near("baseline_span", dist, start_dist if method == "keep_init" else 0)
        if s[-1] == "null":
            need(row["half_span_rms_m"] == signed[s+(method, "plane")]["half_span_rms_m"], "null span")
    phase = t["phase_contrasts"]
    lower = []
    for k, row in phase.items():
        s, side = k[:3], k[-1]
        a, b, c, d = (t["phase_cases"][s+(p, side)] for p in PHASES)
        whole, ab, bc, ac = (f(row, col) for col in ("integer_shift_rms_m", "rms_125_500_m",
                                                   "rms_500_875_m", "rms_125_875_m"))
        check.near("phase_max", f(row, "max_noninteger_rms_m"), max(ab, bc, ac))
        check.triangle(ab, bc, ac, "phase_triangle")
        for x, y, dist in ((a, b, ab), (b, c, bc), (a, c, ac), (b, d, whole)):
            check.norm(x, y, dist, "phase_distance")
        if s[2] == "null":
            need(all(row[col] == phase[s+("plane",)][col] for col in row if col != "side"), "null phase")
            if side == "plane":
                lower.append(abs(f(a, "rms_m")-f(c, "rms_m"))-max(.0001, 10*whole))
    return dict(h2_min_margin_by_reverse_triangle_m=min(lower),
                h2_reverse_triangle_positive=sum(v > 0 for v in lower),
                phase_indicator=dict(Counter(q["distinguishable"] for q in phase.values())))


def load(directory):
    directory = Path(directory)
    arrays, files, report = registry()
    inputs, t = {}, {}
    for name in HEADERS:
        t[name], inputs[name] = table(directory/(name+".csv"), name)
    seeds, init, ids = align(t, arrays, files)
    check = Checks()
    truth, info = truth_check(t, init, check)
    pairs = pair_check(t, truth, check)
    extra = repeats(t, check)
    nfit = sum(r["method"] in FIT for r in t["cases"].values())
    nphase = sum(r["phase"] != "0.5" for r in t["phase_cases"].values())
    need(nfit == 22464 and nphase == 1728 and nfit+nphase == report["declared_fits"], "fit count")
    report.update(tables=inputs, identity=ids, phase_count=len(seeds), main_fits=nfit,
                  additional_fits=nphase, zero_predictor_truth=truth, case_check=info, pairs=pairs,
                  repeats=extra, check_counts=dict(check.calls), max_abs_difference=dict(check.residual))
    return seeds, t, report
