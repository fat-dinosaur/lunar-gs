"""Anonymous E010 archive. No generator imports, label paths or sample assignments."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import re
import sys
from zipfile import ZipFile

import numpy as np
import scipy
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
SCHEMA = "E010.identifiability.1"
N, GSD = 57, 1.5
COUNTS = {"formal": 1728, "demo": 18}
METHODS = ("gs", "normalized", "inverse", "joint", "line")
INIT = ("zero", "plus", "minus")
EXTRA = (.125, .875, 1.5)
OUTPUTS = {"height_m": ("<f8", (N, N)), "valid": ("|b1", (N, N)),
           "fitted": ("<f4", (2, N, N)), "gain": ("<f4", (2,)), "bias": ("<f4", (2,))}
INPUTS = {"slopes": (2, 2), "image": (2, N, N), "spacing_m": ()}
FILES = ("receipt.json", "solutions.npz")
LOCAL = ("PROTOCOL.md", "AMENDMENT.md", "sources.json", "archive.py", "predict.py")


def expect(test, message):
    if not test:
        raise ValueError(message)


def keys(mode):
    return tuple(f"{i:04d}" for i in range(1, COUNTS[mode]+1))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value):
    expect(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "expected SHA-256")
    return value


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"))+"\n").encode("utf-8")


def unique(items):
    expect(len(dict(items)) == len(items), "duplicate JSON member")
    return dict(items)


def clean(path):
    path = Path(path).absolute()
    expect(".." not in path.parts, "ambiguous relative path")
    for p in (*reversed(path.parents), path):
        expect(not p.is_symlink() and not p.is_junction(), "linked path")
    return path.resolve()


def separate(*paths):
    for i, x in enumerate(paths):
        for y in paths[i+1:]:
            expect(not x.is_relative_to(y) and not y.is_relative_to(x), "overlapping roles")


def files(path, names):
    expect(path.is_dir() and {x.name for x in path.iterdir()} == set(names),
           "unexpected inventory in "+str(path))


def read_file(path, limit, expected=None):
    expect(not path.is_symlink() and not path.is_junction() and path.is_file() and
           path.stat().st_size <= limit and path.stat().st_nlink == 1, "unsafe file "+path.name)
    raw = path.read_bytes()
    if expected is not None:
        expect(sha(raw) == pin(expected), "digest mismatch "+path.name)
    return raw


def read_json(path, expected=None, limit=250_000, *, canonical=True):
    raw = read_file(path, limit, expected)
    obj = json.loads(raw, object_pairs_hook=unique)
    expect(isinstance(obj, dict) and (not canonical or encoded(obj) == raw),
           "unexpected JSON encoding")
    return obj


def persist(path, raw):
    """Resume a single owner only. Never overwrite or repair different bytes."""
    temp = path.with_suffix(path.suffix+".part")
    if path.exists():
        expect(not temp.exists() and read_file(path, len(raw)) == raw, "artifact conflict")
    else:
        if temp.exists():
            prefix = read_file(temp, len(raw))
            expect(raw.startswith(prefix), "different interrupted artifact")
            with temp.open("ab") as f:
                f.write(raw[len(prefix):])
        else:
            with temp.open("xb") as f:
                f.write(raw)
        temp.rename(path)
    return sha(raw)


def commitment(file):
    require = read_file(file, 66)
    expect(file.suffix.lower() in (".sha256", ".txt") and
           re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", require), "independent digest required")
    return require[:64].decode("ascii")


def code_ids():
    def stable(path):
        return sha(path.read_bytes().replace(b"\r\n", b"\n"))
    code = {f: stable(HERE/f) for f in LOCAL}
    old = json.loads((HERE/"sources.json").read_bytes())["sha256_lf"]
    for name, expected in old.items():
        expect(stable(ROOT/name) == expected, "changed frozen fit "+name)
    code.update(old)
    upstream = json.loads((HERE.parent/"identifiability/sources.json").read_bytes())["sha256_lf"]
    base = ROOT
    if not (base/next(iter(upstream))).is_file() and base.parent.name == "worktrees":
        base = ROOT.parents[2]
    for name, expected in upstream.items():
        expect(stable(base/name) == expected, "changed upstream "+name)
    return {**code, **upstream}


def configuration():
    return dict(seeds_formal=96, steps=40, main_intercept=.5, extra_horizontal=list(EXTRA), initial=list(INIT),
                methods=list(METHODS), half_angle_deg=16, n=N, spacing_m=GSD, offset_px=0,
                backend="cpu", threads=1)


def environment():
    return dict(python=platform.python_version(), system=platform.system(),
                machine=platform.machine(), numpy=np.__version__, scipy=scipy.__version__,
                torch=str(torch.__version__))


def job(mode, input_sha):
    return dict(schema=SCHEMA, mode=mode, count=COUNTS[mode], input_sha256=pin(input_sha),
                configuration=configuration(), sources_sha256_lf=code_ids(), runtime=environment())


def member_arrays(raw, fields, limit, *, member_ids=None):
    result = {}
    with ZipFile(BytesIO(raw)) as z:
        info = z.infolist()
        expect(len(info) == len(fields) and {x.filename for x in info} == {k+".npy" for k in fields}
               and sum(x.file_size for x in info) <= limit, "bad NPZ inventory")
        for name in fields:
            data = z.read(name+".npy")
            if member_ids is not None:
                expect(data.startswith(b"\x93NUMPY\x01\x00") and sha(data) == pin(member_ids[name]), "input member changed")
            stream = BytesIO(data)
            arr = np.load(stream, allow_pickle=False)
            expect(isinstance(arr, np.ndarray) and arr.flags.c_contiguous and
                   stream.tell() == len(data), "unexpected NPY order or trailing data")
            result[name] = arr
    return result


def array_digest(array):
    a = np.ascontiguousarray(array)
    sig = hashlib.sha256(f"{a.dtype.str}/{a.shape}/".encode("ascii"))
    sig.update(a.tobytes())
    return sig.hexdigest()


def orientation(s):
    tilt = np.tan(np.deg2rad(16.))
    for angle in (0, 37, 90):
        v = tilt*np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        if np.max(abs(s-np.stack([v, -v]))) < 1.e-14:
            expect((angle == 0) == bool((s[:, 1] == 0).all()), "ambiguous horizontal geometry")
            return angle
    raise ValueError("unexpected projection geometry")


def identity(data):
    for name, shape in INPUTS.items():
        a = data[name]
        expect(a.shape == shape and a.dtype.str == "<f8" and np.isfinite(a).all(),
               "invalid anonymous field "+name)
    expect(float(data["spacing_m"]) == GSD, "incorrect spacing")
    return dict(angle_deg=orientation(data["slopes"]), arrays={k: array_digest(data[k]) for k in INPUTS})


def index(root, mode, input_sha, *, exported):
    if exported:
        files(root, {"input.json", "inbox"})
        files(clean(root/"inbox"), {k+".npz" for k in keys(mode)})
    record = read_json(root/"input.json", input_sha, 8_000_000, canonical=False)
    expect(set(record) == {"schema", "mode", "count", "master_sha256", "ledger_sha256",
                           "sources", "inputs"} and record["schema"] == "E010.synthetic.v1" and
           record["mode"] == mode and type(record["count"]) is int and
           record["count"] == COUNTS[mode] and list(record["inputs"]) == list(keys(mode)),
           "wrong anonymous input role or count")
    expect(record["sources"] == json.loads((HERE/"sources.json").read_bytes())["anonymous_sources"],
           "wrong anonymous input source binding")
    pin(record["master_sha256"])
    pin(record["ledger_sha256"])
    for item in record["inputs"].values():
        expect(set(item) == {"arrays", "file_sha256"} and set(item["arrays"]) == set(INPUTS),
               "unexpected input metadata")
        pin(item["file_sha256"])
        for value in item["arrays"].values():
            pin(value)
    return record["inputs"]


def read_input(root, key, item):
    raw = read_file(root/"inbox"/(key+".npz"), 150_000, item["file_sha256"])
    data = member_arrays(raw, INPUTS, 150_000, member_ids=item["arrays"])
    return data, identity(data)


def order(angle):
    expect(angle in (0, 37, 90), "unsupported angle")
    methods = METHODS if angle == 0 else METHODS[:-1]
    records = [(name, k, .5) for name in INIT for k in methods]
    return records+[("zero", "gs", x) for x in EXTRA] if angle == 0 else records


def binding(settings, key, item, identity_row):
    return dict(schema=SCHEMA, key=key, mode=settings["mode"], job_sha256=sha(encoded(settings)),
                input_sha256=settings["input_sha256"], input_record=item, identity=identity_row)


def pack(solutions):
    stream = BytesIO()
    from identifiability import initial
    starts = np.stack([initial(N, GSD, k) for k in INIT])
    np.savez(stream, initial_m=starts, **{k: np.ascontiguousarray(solutions[k]) for k in OUTPUTS})
    return stream.getvalue()


def audit(arrays, angle, *, starts=None, comparison=False):
    slots = order(angle)
    expect(set(arrays) == set(OUTPUTS), "wrong solution fields")
    for name, (dtype, shape) in OUTPUTS.items():
        a = arrays[name]
        expect(a.shape == (len(slots), *shape) and a.dtype.str == dtype and np.isfinite(a).all(),
               "invalid solution "+name)
    from identifiability import initial
    bank = {k: initial(N, GSD, k) for k in INIT}
    if starts is not None:
        expect(starts.shape == (3, N, N) and starts.dtype.str == "<f8" and
               np.isfinite(starts).all(), "incorrect saved initial conditions")
        for key, z in zip(INIT, starts, strict=True):
            if comparison:
                expect(np.all(abs(bank[key]-z) <= 2.e-5+1.e-6*abs(z)), "initial condition changed")
            else:
                expect(np.array_equal(bank[key], z), "initial condition changed")
            bank[key] = z
    first, rows = {}, []
    for i, (init_mode, method, phase) in enumerate(slots):
        initial_z = bank[init_mode]
        j = first.setdefault(init_mode, i)
        for field in ("valid", "gain", "bias"):
            expect(np.array_equal(arrays[field][i], arrays[field][j]), "asymmetric support/exposure")
        active = arrays["valid"][i]
        z = arrays["height_m"][i]
        expect(active[4:-4, 4:-4].all() and np.array_equal(z[~active], initial_z[~active]) and
               abs(z-initial_z).max() <= 2.50001, "incorrect support or update")
        rows.append(dict(init=init_mode, method=method, layer_intercept=phase,
                         init_sha256=array_digest(initial_z), n_valid=int(active.sum()),
                         arrays={name: array_digest(a[i]) for name, a in arrays.items()}))
    return rows


def store(path, b, arrays):
    rows = audit(arrays, b["identity"]["angle_deg"])
    file_sha = persist(path/"solutions.npz", pack(arrays))
    record = dict(binding=b, status="ok", solutions_sha256=file_sha, fits=rows)
    return persist(path/"receipt.json", encoded(record))


def load(path, settings, key, expected=None, *, reference=None, comparison=False):
    expect(path.name == key and not path.is_symlink() and not path.is_junction(), "bad case path")
    files(path, FILES)
    record = read_json(path/"receipt.json", expected)
    b = record["binding"]
    if reference is not None:
        expect(b == reference, "anonymous input identity changed")
    need = binding(settings, key, b["input_record"], b["identity"])
    expect(b == need and record["status"] == "ok", "unbound solution")
    raw = read_file(path/"solutions.npz", 1_500_000, record["solutions_sha256"])
    arrays = member_arrays(raw, {*OUTPUTS, "initial_m"}, 1_500_000)
    starts = arrays.pop("initial_m")
    fits = audit(arrays, b["identity"]["angle_deg"], starts=starts, comparison=comparison)
    if comparison:
        arrays["initial_m"] = starts
    expect(fits == record["fits"], "fit identity mismatch")
    return record, arrays


def count_and_check(records, mode):
    expect([r["binding"]["key"] for r in records] == list(keys(mode)), "incomplete order")
    angles = [r["binding"]["identity"]["angle_deg"] for r in records]
    expect(all(angles.count(deg) == len(records)//3 for deg in (0, 37, 90)), "wrong view counts")
    seen = {}
    for record in records:
        key = sha(encoded(record["binding"]["identity"]))
        output = record["solutions_sha256"]
        expect(seen.setdefault(key, output) == output, "different bytes for identical input")
    n = sum(len(r["fits"]) for r in records)
    expect(n == 14*COUNTS[mode], "wrong fit denominator")
    return n


def manifest(settings, records):
    n = count_and_check(records, settings["mode"])
    items = [dict(key=r["binding"]["key"], status=r["status"], receipt_sha256=sha(encoded(r)))
             for r in records]
    return dict(job=settings, fits=n, cases=items)


def verified(root, mode, signature, *, comparison=False):
    """Validate every solution before any label access. Return metadata, not full arrays."""
    names = {"cases", "prediction.json"}
    if (root/"timing").exists():
        names.add("timing")
    files(root, names)
    folder = clean(root/"cases")
    files(folder, keys(mode))
    h = read_json(root/"prediction.json", signature, 1_800_000)
    settings = h["job"]
    expected = job(mode, settings["input_sha256"])
    expected["runtime"] = settings["runtime"]  # allow comparison on another host
    expect(settings == expected and [r["key"] for r in h["cases"]] == list(keys(mode)),
           "changed sources, configuration, role or order")
    records = []
    for case in h["cases"]:
        k = case["key"]
        r, _ = load(folder/k, settings, k, case["receipt_sha256"], comparison=comparison)
        records.append(r)
    expect(manifest(settings, records) == h, "invalid prediction ledger")
    return h, records
