"""R140. Read ONLY the A tables and hash the public truth formula. No model imports."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import io
import json
import math
import os
from pathlib import Path
import re
from typing import NamedTuple

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
            "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/"records"/"E029"
MODEL = HERE.parents[2]/"05_算法代码"/"pit_forward"/"model.py"
LOCK = {
    "A.csv": "419cadf216994ff19cdbef2f879d7a021fa262a7a3f26fa29335f953c5de44e8",
    "A.json": "c8155a00117f958f7f5a1fcc8c016e764efa5d6df8a5f369807d1b368e09453f",
    "model.py": "ca13dc9c0b15e50d12a86f20c5b51f6bbdaf10dd0f183fa76b643f6c4b522b61"
}
LAWS = ("lambert", "ls")
NOISE = ("0.0", "0.002")
METHODS = ("zero", "corr", "height_geom", "height", "splat_geom", "splat",
           "transport", "ray_light")
WORLDS = "PMF"
VARIANTS = ("base", "low", "high", "wrong", "sub3")
HEADER = ("group law rotate noise world variant sub image_sha method assumed reg "
          "depth index edge loss sse out normal curve_sha").split()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def is_hash(s):
    return re.fullmatch("[0-9a-f]{64}", s) is not None


def digest(raw):
    return sha256(raw).hexdigest()


def number(s):
    x = float(s)
    check(math.isfinite(x) and repr(x) == s, "number not canonical binary64")
    return F(s)


def facts(group):
    """PCG64 random_raw yields a 64-bit word. NumPy uniforms use its upper 53 bits."""
    check(type(group) is int and 0 <= group < 8, "A group")
    data = {}
    for stream, specs in enumerate(((("width", 4., 7.), ("cx", -1., 1.), ("cy", -1., 1.)),
                                     (("P_m", .8, 2.4),))):
        seed = [29, group, stream]
        raw = np.random.PCG64(seed)
        alt = np.random.Generator(np.random.PCG64(seed))
        for name, lo, hi in specs:
            top = int(raw.random_raw()) >> 11
            val = lo+(hi-lo)*(top*2.**-53)
            # Check exact equality to the calls specified in model.py, without running it.
            check(val == float(alt.uniform(lo, hi)), ("uniform", group, name))
            data[name] = val
            if stream:
                data["D53"] = top
                data["P_hex"] = val.hex()
    return data


class Case(NamedTuple):
    group: int
    law: str
    rotate: int
    noise: str
    world: str

    def label(self):
        return "/".join(map(str, self))


@dataclass(frozen=True)
class Row:
    line: int
    d: F
    ix: int | None
    loss: F | None
    sse: F | None
    outside: int | None
    residual: F | None
    image: str
    curve: str

    @property
    def discrete(self):
        return F(self.ix-8, 8) if self.ix is not None else F(0)

    @property
    def edge(self):
        return self.ix in (0, 32)


def cells(groups, worlds=WORLDS):
    return [Case(*v) for v in product(groups, LAWS, range(2), NOISE, worlds)]


def valid_keys():
    return {(c, v, m) for c in cells(range(8))
            for v in (VARIANTS if c.group < 4 else ("base",)) for m in METHODS}


def parse(line, rec):
    check(set(rec) == set(HEADER) and None not in rec.values(), "column count")
    g, r = rec["group"], rec["rotate"]
    check(g in tuple(map(str, range(8))) and r in ("0", "1"), "group/rotate")
    c = Case(int(g), rec["law"], int(r), rec["noise"], rec["world"])
    v, m = rec["variant"], rec["method"]
    check(c.law in LAWS and c.noise in NOISE and c.world in tuple(WORLDS) and
          v in VARIANTS and m in METHODS, "key")
    check(rec["assumed"] == (LAWS[1-LAWS.index(c.law)] if v == "wrong" else c.law)
          and rec["reg"] == {"low": "0.0001", "high": "0.01"}.get(v, "0.001")
          and rec["sub"] == ("3" if v == "sub3" else "2"), "variant")
    image, curve = rec["image_sha"], rec["curve_sha"]
    check(is_hash(image), "image digest")
    d = number(rec["depth"])
    ix = loss = sse = outside = residual = None
    if m == "zero":
        check(d == 0 and rec["edge"] == "0" and not any(
            rec[h] for h in ("index", "loss", "sse", "out", "normal", "curve_sha")), "zero")
    else:
        ix = int(rec["index"])
        check(str(ix) == rec["index"] and 0 <= ix <= 32 and is_hash(curve), "grid")
        edge = ix in (0, 32)
        shift = abs(d-F(ix-8, 8))
        check(rec["edge"] == str(int(edge)) and
              (shift == 0 if edge else shift <= F(1, 16)), "refinement")
        loss = number(rec["loss"])
        check(loss >= 0, "loss")
        if m == "corr":
            check(loss <= 2 and not any(rec[h] for h in ("sse", "out", "normal")), "corr")
        else:
            sse, frac, residual = map(number, (rec["sse"], rec["out"], rec["normal"]))
            outside = round(frac*1681)
            check(0 <= sse <= loss and 0 <= residual < F("2e-10"), "solver")
            check(0 <= outside <= 1681 and float(frac) == outside/1681, "out support")
    return (c, v, m), Row(line, d, ix, loss, sse, outside, residual, image, curve)


def decode(raw):
    f = csv.DictReader(io.StringIO(raw.decode("ascii"), newline=""), strict=True)
    check(f.fieldnames == HEADER, "header")
    rows = {}
    origins = {}
    corrs = {}
    for record in f:
        key, row = parse(f.line_num, record)
        check(key not in rows, "duplicate")
        c, v, m = key
        check(origins.setdefault((c, record["sub"]), row.image) == row.image, "input mismatch")
        if m == "corr":
            fields = (row.d, row.ix, row.loss, row.curve)
            check(corrs.setdefault(row.image, fields) == fields, "corr duplicate input")
        rows[key] = row
    check(rows.keys() == valid_keys(), "missing or extra cell")
    check(f.line_num == len(rows)+1 and raw.endswith(b"\n"), "physical line numbers")
    return rows, origins


def check_manifest(raw, manifest):
    check(manifest.keys() == {"phase", "groups", "rows", "table_sha256"} and
          manifest["phase"] == "A" and manifest["rows"] == 4608 and
          manifest["table_sha256"] == digest(raw), "A report")
    header, *lines = raw.splitlines(keepends=True)
    check(len(lines) == 4608 and list(manifest["groups"]) == list(map(str, range(8))),
          "A row/group count")
    start = 0
    for g in range(8):
        n = 960 if g < 4 else 192
        portion = lines[start:start+n]
        check(all(v.startswith(f"{g},".encode()) for v in portion), "group order")
        check(manifest["groups"][str(g)] ==
              {"sha256": digest(header+b"".join(portion)), "rows": n}, ("group sha", g))
        start += n


def duplicates(origins, sub):
    seen = defaultdict(set)
    for (c, k), image in origins.items():
        if k == sub:
            seen[image].add(c)
    # An observed feature of *this* table. Do not collapse repeated images.
    for ids in seen.values():
        c = next(iter(ids))
        want = {c} if c.world == "P" else {c._replace(rotate=r) for r in (0, 1)}
        check(ids == want, "unexpected hash sharing")
    return dict(unique=len(seen), frequency=dict(sorted(Counter(map(len, seen.values())).items())))


def load():
    raw = (ARCHIVE/"A.csv").read_bytes()
    meta = (ARCHIVE/"A.json").read_bytes()
    hashes = {"A.csv": digest(raw), "A.json": digest(meta), "model.py": digest(MODEL.read_bytes())}
    check(hashes == LOCK, "frozen A sources")
    manifest = json.loads(meta)
    check_manifest(raw, manifest)
    rows, origins = decode(raw)
    facts_by_group = [dict(group=g, **facts(g)) for g in range(8)]
    summary = dict(digests=hashes, shape_and_depth=facts_by_group, lines=len(rows),
                   group_files_verified=len(manifest["groups"]), image_slots=len(origins),
                   unique_images=len(set(origins.values())),
                   by_sub={s: duplicates(origins, s) for s in ("2", "3")})
    z = {g["group"]: F(g["P_m"]) for g in facts_by_group}
    return rows, z, summary


if __name__ == "__main__":
    print(json.dumps(load()[-1], indent=2, allow_nan=False))
