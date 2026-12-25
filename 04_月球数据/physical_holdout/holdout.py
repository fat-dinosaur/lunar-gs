"""E010 sealed synthetic pairs. No prediction, estimation or scoring."""
import base64
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "physical_null/generator.py"
PLAN = HERE / "protocol.json"
CFG = json.loads(PLAN.read_bytes())
SCENE = tuple(CFG["SCENE"])
DEMO = bytes(32)
PUBLIC = ("image", "slopes", "spacing_m")


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(raw):
    return sha256(raw).hexdigest()


def _json(obj):
    return (json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False)+"\n").encode("utf8")


def _read_json(path):
    raw = path.read_bytes()
    obj = json.loads(raw)
    _check(raw == _json(obj), "not canonical JSON: "+path.name)
    return obj, _sha(raw)


def _sources():
    paths = (GEN, PLAN, HERE/"holdout.py")
    return {p.relative_to(HERE.parents[1]).as_posix(): _sha(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in paths}


def _cardinality():
    _check(CFG["angles"] == [0, 37, 90] and CFG["kinds"] == ["null", "weak", "pit"]
           and CFG["depth_m"] == [0, 2], "unexpected physical factors")
    for mode, seeds in (("demo", 1), ("formal", 96)):
        total = seeds * len(CFG["angles"]) * len(CFG["kinds"]) * len(CFG["depth_m"])
        _check(CFG["modes"][mode] == {"seeds": seeds, "count": total}, "inconsistent population")


_cardinality()
SOURCES = _sources()
_check(SOURCES[GEN.relative_to(HERE.parents[1]).as_posix()] == CFG["generator_sha256_lf"],
       "wrong development generator")
spec = importlib.util.spec_from_file_location("_e010_physical_generator", GEN)
_generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_generator)


def _stream(master, domain):
    prefix = b"E010.v1/"+domain+b"/"+master
    index = 0
    while True:
        yield int.from_bytes(sha256(prefix + index.to_bytes(8, "big")).digest()[:4], "big")
        index += 1


def _unique(stream, n):
    accepted = []
    while len(accepted) < n:
        seed = next(stream)
        if seed != 1701 and seed not in accepted:
            accepted.append(seed)
    return accepted


def _shuffled(count, stream):
    """ID at each canonical position. Consecutive canonical positions form twins."""
    size = 1 << 32
    while True:
        indices = list(range(count))
        for m in range(count, 1, -1):
            u = next(stream)
            while u >= size-size % m:
                u = next(stream)
            j = u % m
            indices[m-1], indices[j] = indices[j], indices[m-1]
        if all(x//2 != y//2 for x, y in zip(indices, indices[1:])):
            ids = [None]*count
            for i, pos in enumerate(indices, 1):
                ids[pos] = f"{i:04d}"
            return ids


def _setup(master, demo):
    _cardinality()
    _check(isinstance(master, bytes) and len(master) == 32, "master must be exactly 32 bytes")
    _check(isinstance(demo, bool) and demo == (master == DEMO), "formal/demo isolation")
    _check(SOURCES == _sources(), "source changed during import")
    mode = "demo" if demo else "formal"
    setup = CFG["modes"][mode]
    seeds = [1701] if demo else _unique(_stream(master, b"seed"), setup["seeds"])
    groups = [(seed, angle, kind) for seed in seeds for angle in CFG["angles"] for kind in CFG["kinds"]]
    _check(2*len(groups) == setup["count"], "protocol size")
    ids = _shuffled(setup["count"], _stream(master, b"order"))
    public = dict(schema=CFG["schema"], mode=mode, count=setup["count"],
                  master_sha256=_sha(master), sources=SOURCES.copy())
    private = dict(public, seeds=seeds, master_hex=master.hex(), settings=CFG["settings"].copy(),
                   fields=list(SCENE), versions=dict(python=sys.version.split()[0],
                                                    numpy=np.__version__, scipy=scipy.__version__))
    return public, private, groups, ids


def _npy(value):
    a = np.asarray(value, dtype="<f8", order="C")
    _check(np.isfinite(a).all(), "nonfinite value")
    f = io.BytesIO()
    np.lib.format.write_array(f, a, version=(1, 0), allow_pickle=False)
    return f.getvalue()


def _pack(pub):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED) as z:
        for key in PUBLIC:
            info = ZipInfo(key+".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 0
            info.external_attr = 0x20
            z.writestr(info, pub[key])
    return buffer.getvalue()


def _entry(scene, seed, angle, kind, side, depth):
    n = CFG["settings"]["n"]
    shapes = dict(image=(2, n, n), slope=(2, 2), spacing_m=(), height_m=(n, n),
                  dheight_drelief=(n, n), dimage_drelief=(2, n, n), max_hit_residual_m=(), offset_px=(2, 2))
    _check(set(scene) == set(shapes) == set(SCENE), "SCENE fields")
    members = {}
    for key in SCENE:
        arr = np.asarray(scene[key])
        _check(arr.shape == shapes[key] and arr.dtype == np.float64, "SCENE "+key)
        members[key] = _npy(arr)
    _check(scene["height_m"][n//2, n//2] == -depth and scene["spacing_m"] == CFG["settings"]["spacing"],
           "geometry contract")
    pub = dict(image=members["image"], slopes=members["slope"], spacing_m=members["spacing_m"])
    payload = _pack(pub)
    record = dict(file_sha256=_sha(payload), arrays={k: _sha(v) for k, v in pub.items()})
    secret = dict(seed=seed, angle=angle, kind=kind, side=side, relief_m=depth,
                  file_sha256=record["file_sha256"], arrays={k: _sha(v) for k, v in members.items()})
    return payload, record, secret, members["height_m"]


def _render(group):
    seed, angle, kind = group
    flat, pit = _generator.pair(seed=seed, angle=angle, kind=kind, **CFG["settings"])
    entries = [_entry(obj, seed, angle, kind, side, depth)
               for obj, side, depth in zip((flat, pit), ("flat", "pit"), CFG["depth_m"], strict=True)]
    _check(entries[0][3] != entries[1][3], "missing terrain difference")
    if kind == "null":
        _check(entries[0][0] == entries[1][0], "strict twins differ")
    return flat, pit, entries


def _write(path, raw):
    with path.open("xb") as f:
        f.write(raw)


def _build(root, master, demo):
    root = Path(root)
    public, private, groups, ids = _setup(master, demo)
    root.mkdir(exist_ok=False, parents=True)
    (root/"private").mkdir()
    (root/"inbox").mkdir()
    public["inputs"] = {}
    private.update(cases={}, truth_npy_base64={})
    payloads = {}
    for i, group in enumerate(groups):
        _, _, entries = _render(group)
        for tag, entry in zip(ids[2*i:2*i+2], entries, strict=True):
            payload, record, secret, heights = entry
            public["inputs"][tag] = record
            private["cases"][tag] = secret
            truth = base64.b64encode(heights).decode("ascii")
            saved = private["truth_npy_base64"].setdefault(secret["side"], truth)
            _check(saved == truth, "unexpected seed-dependent height")
            payloads[tag] = payload
    _check(len(payloads) == public["count"], "incomplete population")
    for tag in sorted(payloads):
        _write(root/"inbox"/(tag+".npz"), payloads[tag])
    ledger = _json(private)
    _write(root/"private/ledger.json", ledger)
    public["ledger_sha256"] = _sha(ledger)
    _check(SOURCES == _sources(), "source changed during build")
    _write(root/"input.json", _json(public))
    return json.loads(_json(public))


def build(root, master: bytes):
    """Formal. Caller alone supplies the master after the protocol freeze."""
    return _build(root, master, False)


def build_demo(root):
    """Development only: seed 1701, 18 inputs, explicitly marked demo."""
    return _build(root, DEMO, True)


def _dir(path, expected):
    _check(path.is_dir() and not path.is_symlink(), "expected directory: "+path.name)
    children = list(path.iterdir())
    _check({p.name for p in children} == set(expected) and not any(p.is_symlink() for p in children),
           "directory contents: "+path.name)


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _manifest(root, demo):
    pub, _ = _read_json(root/"input.json")
    _check(set(pub) == {"schema", "mode", "count", "master_sha256", "ledger_sha256", "sources", "inputs"},
           "input.json fields")
    _check(pub["mode"] in CFG["modes"], "unknown mode")
    if demo is not None:
        _check(isinstance(demo, bool) and demo == (pub["mode"] == "demo"), "mode mismatch")
    _check(pub["schema"] == CFG["schema"] and pub["sources"] == SOURCES == _sources(), "schema or source")
    _check(_hex(pub["ledger_sha256"]) and _hex(pub["master_sha256"]), "malformed digest")
    _check((pub["master_sha256"] == _sha(DEMO)) == (pub["mode"] == "demo"), "dummy master")
    count = CFG["modes"][pub["mode"]]["count"]
    _check(type(pub["count"]) is int and pub["count"] == count, "wrong denominator")
    ids = [f"{i:04d}" for i in range(1, count+1)]
    _check(list(pub["inputs"]) == ids, "input IDs")
    _dir(root/"inbox", [tag+".npz" for tag in ids])
    for rec in pub["inputs"].values():
        _check(set(rec) == {"file_sha256", "arrays"} and _hex(rec["file_sha256"])
               and set(rec["arrays"]) == set(PUBLIC) and all(map(_hex, rec["arrays"].values())),
               "malformed input record")
    return pub


def _payload(root, tag, record):
    raw = (root/"inbox"/(tag+".npz")).read_bytes()
    _check(_sha(raw) == record["file_sha256"], tag+" file hash")
    members = {}
    with ZipFile(io.BytesIO(raw)) as z:
        _check(z.namelist() == [k+".npy" for k in PUBLIC], tag+" fields")
        for k in PUBLIC:
            value = z.read(k+".npy")
            _check(_sha(value) == record["arrays"][k], tag+" "+k)
            a = np.load(io.BytesIO(value), allow_pickle=False)
            _check(a.dtype.str == "<f8" and list(a.shape) == CFG["public_arrays"][k]
                   and _npy(a) == value, tag+" "+k+" layout")
            members[k] = value
    _check(raw == _pack(members), tag+" container metadata")
    return raw


def verify_public(root, *, demo=False):
    """Check a standalone, public-only copy without reading a ledger."""
    root = Path(root)
    _dir(root, {"inbox", "input.json"})
    pub = _manifest(root, demo)
    for tag, record in pub["inputs"].items():
        _payload(root, tag, record)
    return pub


def export_public(root, dest):
    """Make a separate public directory. Never load the private ledger."""
    root, dest = Path(root), Path(dest)
    _check(not dest.resolve().is_relative_to(root.resolve()), "export must be separate")
    pub = _manifest(root, None)
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"inbox").mkdir()
    for tag, record in pub["inputs"].items():
        _write(dest/"inbox"/(tag+".npz"), _payload(root, tag, record))
    _write(dest/"input.json", _json(pub))
    return verify_public(dest, demo=(pub["mode"] == "demo"))


def iter_pairs(root, *, demo=False):
    """After prediction commitment. Verify and regenerate scenes before each yield."""
    root = Path(root)
    _dir(root, {"private", "inbox", "input.json"})
    _dir(root/"private", {"ledger.json"})
    pub = _manifest(root, demo)
    ledger, digest = _read_json(root/"private/ledger.json")
    _check(pub["ledger_sha256"] == digest, "ledger identity")
    _check(_hex(ledger["master_hex"]), "malformed master")
    master = bytes.fromhex(ledger["master_hex"])
    meta, private, groups, ids = _setup(master, demo)
    for k, v in meta.items():
        _check(_json(pub[k]) == _json(v), "public "+k)
    _check(set(ledger) == set(private) | {"cases", "truth_npy_base64"}, "ledger fields")
    for k, v in private.items():
        if k == "versions":
            _check(set(ledger[k]) == set(v) and all(isinstance(t, str) for t in ledger[k].values()),
                   "version provenance")
        else:
            _check(_json(ledger[k]) == _json(v), "private "+k)
    _check(set(ledger["truth_npy_base64"]) == {"flat", "pit"} and set(ledger["cases"]) == set(ids),
           "truths or IDs")
    for i, group in enumerate(groups):
        flat, pit, entries = _render(group)
        flat_id, pit_id = ids[2*i:2*i+2]
        for tag, (expected, record, secret, heights) in zip((flat_id, pit_id), entries, strict=True):
            _check(pub["inputs"][tag] == record, tag+" input identity")
            _check((root/"inbox"/(tag+".npz")).read_bytes() == expected, tag+" input replay")
            _check(_json(ledger["cases"][tag]) == _json(secret), tag+" scene identity")
            _check(ledger["truth_npy_base64"][secret["side"]] == base64.b64encode(heights).decode("ascii"),
                   tag+" terrain identity")
        seed, angle, kind = group
        yield dict(seed=seed, angle=angle, kind=kind, flat_id=flat_id, pit_id=pit_id, flat=flat, pit=pit)


def verify(root, *, demo=False):
    """Require a complete successful replay. Return the public manifest."""
    root = Path(root)
    before = (root/"input.json").read_bytes()
    count = sum(2 for _ in iter_pairs(root, demo=demo))
    pub = _manifest(root, demo)
    _check(_json(pub) == before and count == pub["count"], "not a stable complete replay")
    return pub
