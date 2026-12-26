"""R042 independent accounting. Never import E010 code or read the original run."""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from io import BytesIO, StringIO
from itertools import count, product
import json
from math import comb, cos, fsum, isfinite, radians, sin, sqrt, tan
import os
from statistics import median
import sys
from zipfile import ZipFile

from run import BASE, INP, REC, REP, REV, RUN, SRC, check, sha, sources, usage

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.sparse import csr_matrix
from scipy.special import ndtr

PUBLIC = SRC / REP
PACKAGE = RUN / "package"
REPORT = RUN / "report"
DECISION = RUN / "decision"
ANGLES, KINDS, START = (0, 37, 90), ("null", "weak", "pit"), ("zero", "plus", "minus")
METHOD = ("gs", "normalized", "inverse", "joint", "line")
KEYS = [f"{i:04}" for i in range(1, 1729)]
N = dict(cases=32832, pairs=16416, phase_cases=2304, phase_contrasts=576,
         phase_pairs=1152, physical=864, signed_initial=10944)
PRED = "a0b94d410d712b24739f6d1b99c7befa60b312dfb12e81bd8eea75c2f44a2743"
RAW = "a256a5dc2160682aea8528e5c1184a7d0636b71966e766e78ff5abe69a050246"
PHASE = (.125, .5, .875, 1.5)
R, C = np.mgrid[-28:29, -28:29]
R2 = (C*C + R*R)*2.25
MID = R2 <= 144
RIM = (225 <= R2) & (R2 <= 441)
CORE = R2 <= 9
INNER = np.maximum(abs(C), abs(R)) <= 24
EPS = 5e-13  # arithmetic cross-check only. A single changed byte still fails exact replay.


def obj(path):
    def unique(items):
        check(len(items) == len(dict(items)), "duplicate JSON field")
        return dict(items)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def canonical(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"))+"\n").encode()


def array_id(a):
    x = np.ascontiguousarray(a)
    return sha(("%s/%s/" % (x.dtype.str, x.shape)).encode() + x.tobytes(order="C"))


def read_np(raw, dtype, shape):
    buf = BytesIO(raw)
    arr = np.lib.format.read_array(buf, allow_pickle=False)
    check(not buf.read() and arr.dtype.str == dtype and arr.shape == shape
          and arr.flags.c_contiguous and np.isfinite(arr).all(), ("NPY", dtype, shape))
    return arr


def unpack(raw, fields, hashes=None):
    with ZipFile(BytesIO(raw)) as z:
        check(sorted(z.namelist()) == sorted(k+".npy" for k in fields), "members")
        out = {}
        for key, spec in fields.items():
            data = z.read(key+".npy")
            if hashes is not None:
                check(data.startswith(b"\x93NUMPY\x01\x00") and sha(data) == hashes[key], key)
            out[key] = read_np(data, *spec)
    return out


def assignments(master):
    def words(domain):
        for i in count():
            block = b"E010.v1/" + domain + b"/" + master + i.to_bytes(8, "big")
            yield int(sha(block)[:8], 16)

    seeds = {}
    for x in words(b"seed"):
        if x != 1701:
            seeds[x] = None
        if len(seeds) == 96:
            break
    seq = words(b"order")
    groups = list(product(seeds, ANGLES, KINDS))
    for round_no in count(1):
        tags = list(product(groups, ("flat", "pit")))
        for last in range(1727, 0, -1):
            m = last+1
            val = next(u for u in seq if u < (2**32 // m)*m) % m
            tags[val], tags[last] = tags[last], tags[val]
        if all(t[0] != u[0] for t, u in zip(tags, tags[1:])):
            return list(seeds), groups, dict(zip(tags, KEYS, strict=True)), round_no


def design():
    master = bytes.fromhex((PUBLIC/"seed.hex").read_text("ascii"))
    draw, index = obj(PUBLIC/"draw.json"), obj(PUBLIC/"input.json")
    check(len(master) == 32 and sha(master) == draw["master_sha256"] == index["master_sha256"]
          and (draw["seeds"], draw["pairs"], draw["inputs"]) == (96, 864, 1728), "master")
    check(sha((PUBLIC/"input.json").read_bytes()) == INP and index["mode"] == "formal"
          and list(index["inputs"]) == KEYS and index["count"] == 1728, "public ledger")
    for folder in ("public", "source"):
        check(sha((RUN/folder/"input.json").read_bytes()) == INP and
              sorted(p.name for p in (RUN/folder/"inbox").iterdir()) == [k+".npz" for k in KEYS],
              folder)
    path = RUN/"source/private/ledger.json"
    check(sha(path.read_bytes()) == index["ledger_sha256"], "source ledger")
    ledger = obj(path)
    seeds, groups, ids, rounds = assignments(master)
    check(ledger["seeds"] == seeds and ledger["master_hex"] == master.hex()
          and list(ledger["cases"]) == KEYS, "assignment")
    reference, truth_sha = {}, {}
    for side, depth in (("flat", 0), ("pit", 2)):
        data = base64.b64decode(ledger["truth_npy_base64"][side], validate=True)
        truth_sha[side] = sha(data)
        reference[side] = read_np(data, "<f8", (57, 57))
        check(np.max(abs(reference[side] + depth*np.exp(-R2/72.))) < 1e-15, side)
    for ((s, a, k), side), ident in ids.items():
        r, x = ledger["cases"][ident], index["inputs"][ident]
        check((r["seed"], r["angle"], r["kind"], r["side"]) == (s, a, k, side)
              and r["relief_m"] == (2 if side == "pit" else 0)
              and r["arrays"]["height_m"] == truth_sha[side] and r["file_sha256"] == x["file_sha256"]
              and all(r["arrays"]["slope" if f == "slopes" else f] == v
                      for f, v in x["arrays"].items()), ident)
    meta = dict(master_sha256=sha(master), input_sha256=INP, ledger_sha256=index["ledger_sha256"],
                truth_npy=truth_sha, shuffle_attempts=rounds, seeds=len(seeds), groups=len(groups),
                input_ids=len(ids), input_members=3*len(ids), original_draw_utc=draw["utc"])
    return groups, ids, index["inputs"], reference, ledger["cases"], meta


def as_rows(raw):
    r = csv.DictReader(StringIO(raw.decode("utf8"), newline=""))
    check(r.fieldnames and len(r.fieldnames) == len(set(r.fieldnames)), "CSV fields")
    check(not {"time", "seconds", "utc", "duration"} & set(r.fieldnames), "clock in table")
    rows = list(r)
    check(all(None not in row and None not in row.values() for row in rows), "CSV shape")
    return rows


def compare_csv(ref, new, n):
    a, b = as_rows(ref), as_rows(new)
    check(len(a) == len(b) == n and list(a[0]) == list(b[0]), "table structure")
    wrong = Counter()
    peaks = defaultdict(float)
    for i, (r, t) in enumerate(zip(a, b, strict=True)):
        if r != t:
            for k, val in r.items():
                if val != t[k]:
                    wrong[k] += 1
                    try:
                        d = abs(float(val)-float(t[k]))
                    except ValueError:
                        continue
                    if isfinite(d):
                        peaks[k] = max(peaks[k], d)
    return b, dict(rows=n, fields=len(b[0]), cells=n*len(b[0]), equal=ref == new,
                   sha256=sha(new), ref_sha256=sha(ref), mismatches=dict(wrong),
                   max_abs_diff=dict(peaks))


def compare_tables():
    old_raw, new_raw = PUBLIC/"raw_summary.json", REPORT/"summary.json"
    old_dec, new_dec = SRC/REC/"summary.json", DECISION/"decision.json"
    check(sha(old_raw.read_bytes()) == RAW and obj(old_dec)["raw_sha256"] == RAW, "report pin")
    root = PUBLIC/"raw_tables"
    index = obj(root/"tables.json")
    rows, summary, public_z = {}, {}, {}
    files = ["tables.json"]
    for key, n in N.items():
        name = key+".csv"
        spec = index[name]
        header, body = None, []
        for i, part in enumerate(spec["parts"], 1):
            fname = part["name"]
            check(fname == f"{key}_{i:02}.csv", "part order")
            files.append(fname)
            raw = (root/fname).read_bytes()
            head, tail = raw.split(b"\n", 1)
            check(sha(raw) == part["sha256"] and tail.count(b"\n") == part["rows"]
                  and (header is None or header == head) and tail.endswith(b"\n"), fname)
            header = head
            body.append(tail)
        raw = header+b"\n"+b"".join(body)
        check(n == spec["rows"] and sha(raw) == spec["sha256"]
              == obj(old_raw)["table_sha256"][name], name)
        fresh = (REPORT/name).read_bytes()
        check(sha(fresh) == obj(new_raw)["table_sha256"][name], "report "+name)
        rows[key], summary[key] = compare_csv(raw, fresh, n)
        if key in ("cases", "phase_cases"):
            for row in as_rows(raw):
                if row["method"] not in METHOD:
                    continue
                k = row["flat_id"] if row["side"] == "plane" else row["pit_id"]
                slot = (k, row["init"], row["method"], float(row.get("phase", .5)))
                h = row["prediction_sha256"]
                check(h == public_z.setdefault(slot, h), "public reference phase mismatch")
    check(len(index) == 7 and len(files) == 21 and sorted(files) == sorted(p.name for p in root.iterdir()),
          "parts")
    for name, other, n in (("seeds", "trials", 96), ("strata", "strata", 1140)):
        rows[name], summary[name] = compare_csv((SRC/REC/(other+".csv")).read_bytes(),
                                                (DECISION/(name+".csv")).read_bytes(), n)
    fresh, decision = obj(new_raw), obj(new_dec)
    check(fresh["counts"] == N and fresh["groups"] == 864 and fresh["seeds"] == decision["n"] == 96
          and fresh["input_sha256"] == decision["input_sha256"] == INP
          and fresh["prediction_sha256"] == decision["prediction_sha256"] == sha((PACKAGE/"prediction.json").read_bytes())
          and decision["raw_sha256"] == sha(new_raw.read_bytes())
          and decision["decide_sha256"] == sha((PUBLIC/"decide.py").read_bytes()), "internal pins")
    for name, old, new in (("raw_summary", old_raw, new_raw), ("decision", old_dec, new_dec)):
        r, t = obj(old), obj(new)
        summary[name] = dict(equal=old.read_bytes() == new.read_bytes(), sha256=sha(new.read_bytes()),
                             ref_sha256=sha(old.read_bytes()), differing_keys=[
                                 k for k in sorted(set(r) | set(t)) if k not in r or k not in t or r[k] != t[k]])
    check(len(public_z) == 24192, 'public height hashes')
    return rows, summary, decision, public_z


def slots(angle):
    return [(i, m, .5) for i in START for m in METHOD if m != "line" or not angle] + [
        ("zero", "gs", p) for p in PHASE if not angle and p != .5]


def initial():
    base = .24*np.cos(.555*C-.345*R+.4) + .16*np.sin(.315*C+.75*R)
    base -= np.mean(base)
    plus = .25*base/np.std(base)
    return np.stack([np.zeros_like(base), plus, -plus])


def stats(v):
    return dict(mean=fsum(v)/len(v), median=median(v), low=min(v), high=max(v))


class Packages:
    """Read each ID once. Bind every row to the new receipt and compare its published commitment."""

    def __init__(self, public_z):
        self.public_z = public_z
        self.z_mismatches = []
        self.new, self.ref = obj(PACKAGE/"prediction.json"), obj(PUBLIC/"prediction.json")
        self.receipts, self.seen, self.identical = {}, {}, 0
        self.timings, self.missing = defaultdict(list), []
        self.counts, self.masks = Counter(), Counter()
        self.arrays = {f: hashlib.sha256() for f in
                       ("initial_m", "height_m", "valid", "fitted", "gain", "bias", "solutions.npz")}
        self.pred = sha((PACKAGE/"prediction.json").read_bytes())
        check(sha((PUBLIC/"prediction.json").read_bytes()) == PRED
              == (PUBLIC/"prediction.sha256").read_text("ascii").strip(), "old signature")
        check(self.pred == (RUN/"prediction.sha256").read_text("ascii").strip(), "new signature")
        for h in (self.new, self.ref):
            j = h["job"]
            check(j["input_sha256"] == INP and j["mode"] == "formal" and j["count"] == 1728
                  and h["fits"] == 24192 and [c["key"] for c in h["cases"]] == KEYS
                  and all(c["status"] == "ok" for c in h["cases"]), "manifest")
        check(sorted(p.name for p in (PACKAGE/"cases").iterdir()) == KEYS, "case paths")
        self.bank = initial()

    def load(self, key, angle, meta):
        packet = (RUN/"public/inbox"/(key+".npz")).read_bytes()
        check(sha(packet) == meta["file_sha256"]
              and packet == (RUN/"source/inbox"/(key+".npz")).read_bytes(), key)
        data = unpack(packet, {"image": ("<f8", (2, 57, 57)), "slopes": ("<f8", (2, 2)),
                               "spacing_m": ("<f8", ())}, meta["arrays"])
        direction = np.array([cos(radians(angle)), sin(radians(angle))])*tan(radians(16))
        check(data["spacing_m"].item() == 1.5 and
              np.max(abs(data["slopes"]-np.stack([direction, -direction]))) < 1e-14, key+" camera")
        path = PACKAGE/"cases"/key
        check(sorted(p.name for p in path.iterdir()) == ["receipt.json", "solutions.npz"], key)
        rec = obj(path/"receipt.json")
        raw = (path/"receipt.json").read_bytes()
        check(raw == canonical(rec) and sha(raw) == self.new["cases"][int(key)-1]["receipt_sha256"]
              and rec["status"] == "ok", key+" receipt")
        old = self.ref["cases"][int(key)-1]["receipt_sha256"]
        self.identical += int(old == sha(raw))
        b = rec["binding"]
        ids = {k: array_id(v) for k, v in data.items()}
        check(b == dict(schema=self.new["job"]["schema"], key=key, mode="formal",
                        job_sha256=sha(canonical(self.new["job"])), input_sha256=INP,
                        input_record=meta, identity=dict(angle_deg=angle, arrays=ids)), key+" binding")
        # Also compare normalized receipts if the platform string changed the job hash.
        anchored = rec | {"binding": b | {"job_sha256": sha(canonical(self.ref["job"]))}}
        self.receipts[key] = sha(canonical(anchored)) == old
        blob = (path/"solutions.npz").read_bytes()
        dig = sha(blob)
        check(dig == rec["solutions_sha256"] == self.seen.setdefault(meta["file_sha256"], dig),
              key+" solutions")
        self.arrays["solutions.npz"].update(key.encode()+bytes.fromhex(dig))
        rows = slots(angle)
        n = len(rows)
        x = unpack(blob, {"initial_m": ("<f8", (3, 57, 57)), "height_m": ("<f8", (n, 57, 57)),
                          "valid": ("|b1", (n, 57, 57)), "fitted": ("<f4", (n, 2, 57, 57)),
                          "gain": ("<f4", (n, 2)), "bias": ("<f4", (n, 2))})
        bank = x.pop("initial_m")
        check(np.max(abs(bank-self.bank)) < 1e-14 and len(rec["fits"]) == n, key+" starts")
        init_id = [array_id(row) for row in bank]
        for d in init_id:
            self.arrays["initial_m"].update(key.encode()+bytes.fromhex(d))
        fits, common = {}, {}
        clock = PACKAGE/"timing"/(key+".json")
        log = obj(clock) if clock.exists() else None
        if log is None:
            self.missing.append(key)
        else:
            check(len(log) == n, key+" clock rows")
        for j, (init, method, phase) in enumerate(rows):
            tag = dict(init=init, method=method, layer_intercept=phase)
            mat = {name: val[j] for name, val in x.items()}
            digests = {name: array_id(val) for name, val in mat.items()}
            if self.public_z.pop((key, init, method, phase)) != digests["height_m"]:
                self.z_mismatches.append([key, init, method, phase])
            for name, digest in digests.items():
                self.arrays[name].update(key.encode()+bytes.fromhex(digest))
            mask = mat["valid"]
            count_valid = int(mask.sum())
            self.masks[count_valid] += 1
            z0 = START.index(init)
            check(rec["fits"][j] == dict(**tag, arrays=digests, n_valid=count_valid,
                                         init_sha256=init_id[z0]), key+" fit "+str(j))
            change = mat["height_m"] - bank[z0]
            support = tuple(digests[s] for s in ("valid", "gain", "bias"))
            check(support == common.setdefault(init, support) and mask[INNER].all()
                  and not np.any(change[~mask]) and np.max(abs(change)) <= 2.50001, key+" support")
            fits[init, method, phase] = mat
            self.counts["main" if phase == .5 else "extra"] += 1
            self.counts[method] += 1
            if log is not None:
                t = log[j]["seconds"]
                check(log[j] == dict(**tag, seconds=t) and isfinite(t) and t > 0, key+" timing")
                self.timings[method].append(t)
        return data, bank, fits

    def report(self):
        check(not self.public_z and sorted(self.receipts) == KEYS and self.counts["main"] == 22464
              and self.counts["extra"] == 1728 and sum(self.masks.values()) == 24192, "fits")
        check(sorted(p.name for p in (PACKAGE/"timing").iterdir()) ==
              [k+".json" for k in KEYS if k not in self.missing], "timing inventory")
        return dict(prediction_sha256=self.pred, ref_sha256=PRED, equal=self.pred == PRED,
                    runtime=self.new["job"]["runtime"], runtime_equal=(
                        self.new["job"]["runtime"] == self.ref["job"]["runtime"]),
                    exact_receipts=self.identical, job_rebound_receipts=sum(self.receipts.values()),
                    unconfirmed_after_rebinding=[k for k, ok in self.receipts.items() if not ok],
                    direct_height_matches=24192-len(self.z_mismatches),
                    first_height_mismatches=self.z_mismatches[:12],
                    distinct_inputs=len(self.seen), masks=dict(self.masks), fits=dict(self.counts),
                    array_rows={"initial_m": 5184, **{k: 24192 for k in
                                ("height_m", "valid", "fitted", "gain", "bias")}},
                    ordered_sha256={k: h.hexdigest() for k, h in self.arrays.items()},
                    seconds_by_method={k: dict(n=len(v), sum=fsum(v), **stats(v))
                                       for k, v in self.timings.items()},
                    missing_timing_ids=self.missing, seconds_in_public_tables=False)


def rms(v):
    v = np.ravel(v).astype(float, copy=False)
    return sqrt(float(v @ v)/v.size)


def depth(z):
    return float(np.average(z[RIM])-np.average(z[CORE]))


def npy_id(a):
    buf = BytesIO()
    np.lib.format.write_array(buf, np.asarray(a, dtype="<f8"), version=(1, 0), allow_pickle=False)
    return sha(buf.getvalue())


class Ledger:
    """Compare generated values by full row keys, independent of CSV row order."""
    fields = ("seed", "angle_deg", "kind", "init", "method", "phase", "side", "metric")

    def __init__(self, tables):
        self.data = {}
        self.error, self.cells = defaultdict(float), Counter()
        self.keys = lambda r: tuple(str(r.get(f, "")) for f in self.fields)
        for name, rows in tables.items():
            d = {self.keys(r): r for r in rows}
            check(len(d) == len(rows), "duplicate "+name)
            self.data[name] = d

    def test(self, table, row):
        key = self.keys(row)
        actual = self.data[table].pop(key)
        check(set(actual) == set(row), (table, key, set(actual) ^ set(row)))
        self.cells[table] += len(actual)
        for f, expected in row.items():
            v = actual[f]
            if isinstance(expected, (float, np.floating)):
                delta = abs(float(v)-expected)
                check(delta <= EPS, (table, key, f, v, expected))
                self.error[table] = max(self.error[table], float(delta))
            else:
                check(v == str(expected), (table, key, f, v, expected))

    def finish(self):
        check(not any(self.data.values()), {k: len(t) for k, t in self.data.items()})
        return dict(checked_cells=dict(self.cells), tolerance=EPS, max_abs_difference=dict(self.error))


def evaluate(z, init, truth, obs, coeffs, fit):
    residual = z-truth
    warped = []
    for c, (east, south) in zip(coeffs, obs["slopes"], strict=True):
        coords = (R[MID]+28 + z[MID]*(south/1.5), C[MID]+28 + z[MID]*(east/1.5))
        warped.append(map_coordinates(c, coords, order=3, mode="mirror", prefilter=False))
    values = dict(n=int(MID.sum()), n_inner=int(INNER.sum()), center_m=float(z[28, 28]),
                  true_center_m=float(truth[28, 28]), depth_m=depth(z), true_depth_m=depth(truth),
                  rms_m=rms(z[MID]), centered_rms_m=float(np.std(z[MID])),
                  mae_m=float(np.mean(abs(residual[MID]))), rmse_m=rms(residual[MID]),
                  inner_mae_m=float(np.mean(abs(residual[INNER]))), update_rms_m=rms((z-init)[MID]),
                  image_pair_rms=.5*rms(warped[0]-warped[1]), prediction_sha256=array_id(z),
                  fitted_rms="", n_valid="")
    if fit is not None:
        values.update(n_valid=int(fit["valid"].sum()),
                      fitted_rms=rms((fit["fitted"]-obs["image"])[:, MID]))
    return values


@lru_cache(maxsize=3)
def quadrature(angle):
    """Independent specialization to the aligned, self-luminous E010 cameras."""
    # Midpoints on a 67-pixel strip, including 5 pixels of margin per end.
    u = (np.arange(268)-133.5)/4
    dist = u[None, :]-np.arange(-28, 29)[:, None]
    w = ndtr((dist+.5)/.55)-ndtr((dist-.5)/.55)
    w[abs(dist) > 5.5] = 0.
    proj = csr_matrix(w/w.sum(axis=1, keepdims=True))
    xy = (u[None, :]+1j*u[:, None])*1.5*complex(cos(radians(angle)), -sin(radians(angle)))
    along, across = xy.real, xy.imag
    geometry = []
    residuals = []
    for slope, d in product((tan(radians(16)), -tan(radians(16))), (0., 2.)):
        h = np.zeros_like(along)
        for _ in range(12):
            x = along-slope*h
            f = -np.exp(-(x*x+across*across)/72.)
            g = 1.-slope*d*x*f/36.
            res = h-d*f
            peak = float(np.max(np.abs(res)))
            if peak <= 2e-13:
                residuals.append(peak)
                break
            h -= res/g
        else:
            raise ArithmeticError("intersection")
        # Only motion along the epipolar axis contributes because transverse slope is zero.
        geometry.append((2*np.pi*(x/8.1+across/27.), 2*np.pi*(x/5.8-across/12.7), -slope*f/g))
    return proj, geometry, max(residuals)


def physical_checks(seed, angle, kind):
    proj, geometry, hit = quadrature(angle)
    phi = np.random.default_rng(seed).uniform(0., 2*np.pi, 4)
    amplitude = {"null": 0., "weak": .02, "pit": 1.}[kind]
    largest = 0.
    if amplitude:
        for alpha, beta, dx in geometry:
            along_grad = 2*np.pi*(.023/5.8*np.cos(beta+phi[3])-.039/8.1*np.sin(alpha+phi[2]))
            deriv = amplitude*along_grad*dx
            image = proj @ (proj @ deriv).T
            largest = max(largest, float(np.max(np.abs(image))))
    return largest, hit


def remeasure(tables, packs, assignment, idx, refs, records, group, facts):
    seed, angle, kind = group
    tags = [assignment[group, side] for side in ("flat", "pit")]
    label = dict(seed=seed, angle_deg=angle, kind=kind, flat_id=tags[0], pit_id=tags[1])
    sides = ("plane", "pit")
    obs, banks, fits = zip(*(packs.load(k, angle, idx[k]) for k in tags), strict=True)
    check(np.array_equal(banks[0], banks[1]), group)
    images = [x["image"] for x in obs]
    image_ids = list(map(array_id, images))
    coeff = [[spline_filter(x, mode="mirror") for x in im] for im in images]
    same = image_ids[0] == image_ids[1]
    check(same == (kind == "null"), group)
    row = tables.data["physical"][tables.keys(label)]
    hit, grad = float(row["hit_max_m"]), float(row["derivative_max"])
    check(0 <= hit <= 2e-13 and npy_id(hit) in [records[k]["arrays"]["max_hit_residual_m"] for k in tags]
          and isfinite(grad) and grad >= 0 and (grad == 0) == same, group)
    analytic_grad, analytic_hit = physical_checks(*group)
    tables.test("physical", dict(**label, image_change_rms=rms(images[1]-images[0]),
                                 derivative_max=analytic_grad, hit_max_m=analytic_hit))
    truth = (refs["flat"], refs["pit"])
    d = truth[1]-truth[0]
    t = d[MID]
    terrain = {}
    methods = list(METHOD) if angle == 0 else list(METHOD[:-1])
    methods += ["keep_init", "always_zero"]
    cases = [(i, m, None) for i in START for m in methods]
    if not angle:
        cases += [("zero", "gs", p) for p in PHASE]
    for init, method, phase in cases:
        tag = dict(**label, init=init, method=method, equal_images=same)
        z0 = banks[0][START.index(init)]
        prefix = "" if phase is None else "phase_"
        if phase is None:
            tag.update(init_sha256=array_id(z0))
        else:
            tag.update(phase=phase)
        z, metrics = [], []
        for j, side in enumerate(sides):
            fit = fits[j].get((init, method, phase or .5))
            if method in METHOD:
                check(fit is not None, (group, tag))
                est = fit["height_m"]
            else:
                est = z0 if method == "keep_init" else banks[j][0]
            z.append(est)
            values = evaluate(est, z0, truth[j], obs[j], coeff[j], fit)
            metrics.append(values)
            extra = {} if prefix else {"image_sha256": image_ids[j]}
            tables.test(prefix+"cases", dict(**tag, **values, side=side, **extra))
        terrain[init, method, phase] = z
        p = z[1]-z[0]
        q = p[MID]
        if same:
            check(not np.any(p), (group, tag))
        ma = [x["mae_m"] for x in metrics]
        pair = dict(mean_mae_m=sum(ma)/2, worst_mae_m=max(ma),
                    mean_rmse_m=sum(x["rmse_m"] for x in metrics)/2, diff_center_m=float(p[28, 28]),
                    diff_depth_m=depth(p), true_diff_depth_m=depth(d), diff_rms_m=rms(q),
                    true_diff_rms_m=rms(t), diff_mae_m=float(np.average(abs(q-t))),
                    response=float(np.sum(q*t)/np.sum(t**2)))
        if not prefix:
            pair.update(lower_mae_m=float(np.mean(abs(t))/2) if same else "",
                        lower_rmse_m=rms(t)/2 if same else "")
            facts[seed, angle, kind, init, method] = dict(
                flat_centered_rms_m=metrics[0]["centered_rms_m"], pit_mae_m=ma[1],
                response=pair["response"], mean_mae_m=pair["mean_mae_m"], diff_depth_m=depth(p),
                depth_diff_error_m=abs(depth(p)-depth(d)))
        tables.test(prefix+"pairs", dict(**tag, **pair))
    for method, j in product(methods, (0, 1)):
        span = (terrain["plus", method, None][j]-terrain["minus", method, None][j])/2
        val = rms(span[MID])
        tables.test("signed_initial", dict(**label, method=method, side=sides[j], half_span_rms_m=val))
        facts[seed, angle, kind, "zero", method][sides[j]+"_span_m"] = val
    if angle == 0:
        for j, side in enumerate(sides):
            a, b, c, e = (terrain["zero", "gs", p][j][MID] for p in PHASE)
            ctrl, x, y, diff = rms(e-b), rms(a-b), rms(c-b), rms(c-a)
            peak = max(x, y, diff)
            tables.test("phase_contrasts", dict(**label, method="gs", init="zero", side=side,
                        integer_shift_rms_m=ctrl, rms_125_500_m=x, rms_500_875_m=y,
                        rms_125_875_m=diff, max_noninteger_rms_m=peak,
                        distinguishable=peak > 1e-5 and peak > 10*ctrl))
            if kind == "null" and side == "plane":
                facts[seed] = (diff, ctrl)


def lower(k):
    if not k:
        return 0.
    lo, hi = 0., 1.
    for _ in range(80):
        x = (lo+hi)/2
        tail = fsum(comb(96, i)*x**i*(1-x)**(96-i) for i in range(k, 97))
        if tail > .0125:
            hi = x
        else:
            lo = x
    return (lo+hi)/2


def decisions(tables, facts, seeds, record):
    tests = ("H1", "H2", "H3", "H4")
    counts = dict.fromkeys(tests, 0)
    columns = defaultdict(list)
    for seed in seeds:
        def gap(angle, texture, init, field):
            vals = [facts[seed, angle, texture, init, m][field] for m in ("gs", "normalized")]
            return vals[1]-vals[0]

        flat = min(-gap(a, "null", "zero", "flat_centered_rms_m") for a in ANGLES)
        shift, ctrl = facts[seed]
        strong = min(facts[seed, a, "pit", "zero", "gs"]["response"] for a in ANGLES)
        weak = max(abs(facts[seed, a, "weak", "zero", "gs"]["response"]) for a in ANGLES)
        changes = {f"pit_{a}_{init}": gap(a, "pit", init, "pit_mae_m") for a, init in product(ANGLES, START)}
        worst = max(changes.values())
        continuous = dict(min_flat_gap_m=flat, phase_shift_m=shift, control_shift_m=ctrl,
                          min_strong=strong, max_abs_weak=weak, worst_pit_increase_m=worst, **changes)
        passes = dict(H1=flat > .001, H2=shift > .0001 and shift > 10*ctrl,
                      H3=strong > .5 and weak < .1, H4=flat > .001 and worst <= 0)
        tables.test("seeds", dict(seed=seed, **continuous, **passes))
        for name, flag in passes.items():
            counts[name] += int(flag)
        for name, val in continuous.items():
            columns[name].append(val)
    for name, values in columns.items():
        col = "contrasts" if name.startswith("pit_") else "checks"
        expected = stats(values)
        if col == "contrasts":
            expected["worse"] = sum(v > 0 for v in values)
        actual = record[col][name]
        check(actual.keys() == expected.keys()
              and all(abs(actual[k]-expected[k]) <= EPS for k in expected), name)
    for a, kind, init, method in product(ANGLES, KINDS, START, (*METHOD, "always_zero", "keep_init")):
        if a and method == "line":
            continue
        values = [facts[s, a, kind, init, method] for s in seeds]
        for metric in values[0]:
            tables.test("strata", dict(angle_deg=a, kind=kind, init=init, method=method,
                                       metric=metric, **stats([x[metric] for x in values])))
    # Exact integer tails with a common 2^96 denominator, Holm by distinct tail values.
    numer = {h: sum(comb(96, i) for i in range(97-k)) for h, k in counts.items()}
    outputs = {}
    for h, n in numer.items():
        adjusted = min(2**96, max(x*sum(v >= x for v in numer.values())
                                   for x in set(numer.values()) if x <= n))
        expected = dict(n=96, success=counts[h], one_sided_p=n/2**96, holm_p=adjusted/2**96,
                        passed=(20*adjusted <= 2**96), simultaneous_lower=lower(counts[h]))
        actual = record["tests"][h]
        check(actual.keys() == expected.keys() and all(
            abs(actual[k]-v) < 2e-15 if k == "simultaneous_lower" else actual[k] == v
            for k, v in expected.items()), h)
        outputs[h] = expected
    changes = [v for name, values in columns.items() if name.startswith("pit_") for v in values]
    return dict(tests=outputs, pit_delta_m=dict(n=len(changes), positive=sum(x > 0 for x in changes),
                                               **stats(changes)))


def execution():
    trace = [json.loads(row) for row in (BASE/"run.jsonl").read_text("utf8").splitlines()]
    check(trace[-1]["stage"] == "complete", "run incomplete")
    elapsed = {}
    for row in trace:
        if row["stage"] == "launch":
            start = row["seconds"]
        elif row["stage"] == "done":
            check(not any(row["exit"]), "failed process")
            elapsed["+".join(row["tasks"])] = round(row["seconds"]-start, 3)
    finished = {}
    for i in (0, 1):
        outputs = sorted(BASE.glob(f"worker{i}*.log"))
        saves, seen = [], []
        for path in outputs:
            for row in path.read_text("utf8").splitlines():
                if row.endswith(" saved"):
                    saves.append(row.split()[0])
                elif row.endswith(" verified"):
                    seen.append(row.split()[0])
                else:
                    raise ValueError("unexpected log line "+row)
        check(sorted(set(saves) | set(seen)) == KEYS[i::2] and len(set(saves)) == len(saves),
              f"worker {i}")
        finished[i] = dict(saved=len(saves), verified=len(seen))
    check(trace[-1]["seconds"] < 12600 and max(r["size_4k"] for r in trace) < 4_000_000_000
          and min(r["free"] for r in trace) > 45*2**30, "budget")
    return dict(runner_seconds=trace[-1]["seconds"], stage_seconds=elapsed, workers=finished,
                start_unix_s=float((BASE/"start.txt").read_text("ascii")),
                resume_attempts=sum(r["stage"] == "start" for r in trace)-1,
                checks=len(trace), size_4k_max=max(r["size_4k"] for r in trace),
                free_min=min(r["free"] for r in trace), log_sha256=sha((BASE/"run.jsonl").read_bytes()))


def main():
    check(BASE.resolve() == BASE and SRC.resolve() == SRC and RUN.resolve() == RUN, "scope")
    usage()
    run_stats = execution()
    hashes = sources(False)
    groups, ids, idx, refs, records, source = design()
    rows, compared, record, public_z = compare_tables()
    tables = Ledger(rows)
    packs = Packages(public_z)
    facts = {}
    for i, group in enumerate(groups, 1):
        remeasure(tables, packs, ids, idx, refs, records, group, facts)
        if i % 144 == 0:
            usage()
            print("verified", i, "pairs", file=sys.stderr, flush=True)
    arrays = packs.report()
    stats_check = decisions(tables, facts, sorted({g[0] for g in groups}), record)
    independent = tables.finish()
    check(all(independent["checked_cells"][k] == compared[k]["cells"] for k in rows), "cells")
    success = all(v["equal"] for v in compared.values()) and arrays["equal"] and (
        arrays["exact_receipts"] == 1728 and arrays["direct_height_matches"] == 24192)
    evidence = dict(revision=REV, exact=success, execution=run_stats, source_count=len(hashes),
                    source_manifest_sha256=sha(json.dumps(hashes, sort_keys=True).encode()),
                    design=source, packages=arrays, comparisons=compared, arithmetic=independent,
                    decisions=stats_check)
    print(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False))
    check(success, "nonidentical replay, see diagnostics above")


if __name__ == "__main__":
    main()
