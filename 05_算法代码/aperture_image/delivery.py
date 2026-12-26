"""E022 private array storage, commitment and offline validation of all station statistics."""
import ast
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np

import contract as c
import observables

c.require(c.HERE == Path(__file__).resolve().parent and
          Path(observables.__file__).resolve() == c.HERE/"observables.py", "wrong image modules")
N, summarize = observables.N, observables.summarize

UPDATES = c.METHODS[2:6]
BOOL = (set(c.MASKS) | {k+"_inside" for k in c.METHODS[1:]} |
        {k+"_"+f for k in UPDATES for f in ("valid", "usable")})
MAPS = (BOOL | set(c.METHODS) | {k+"_coverage" for k in UPDATES} |
        {"gap", "peak", "plane_offset_es", "raw", "residual_init_m", "slopes"})
PRESSURE = {"key", "axis_m", "disc_m", "full"}


def identify(array):
    a = np.ascontiguousarray(array)
    c.require(not a.dtype.hasobject, "forbidden object array")
    h = hashlib.sha256(c.encode([a.dtype.str, list(a.shape)]))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


@lru_cache(maxsize=1)
def orientation():
    """Same frozen pure function as the solver, without importing the camera runtime."""
    path = c.ROOT/"05_算法代码/external/guarded.py"
    tree = ast.parse(path.read_bytes(), str(path))
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "orientation"]
    tree.body = [fn]
    ns = dict(np=np, SPACING=1.5)
    exec(compile(tree, str(path), "exec"), ns)
    return ns["orientation"]


def audit(result, maps):
    ok = result["status"] == "ok"
    c.require(set(maps) == (MAPS if ok else set()), "unexpected array inventory")
    c.require(result["sparse"]["status"] and (not ok or result["chosen"] is not None),
              "incomplete solver record")
    if not ok:
        return
    c.require(result["chosen"] == result["modes"]["balanced"]["refined"][0], "substitute peak")
    shape = dict(slopes=(2, N, N, 2), plane_offset_es=(3,))
    for k, a in maps.items():
        c.require(a.shape == shape.get(k, (N, N)) and a.dtype.kind == ("b" if k in BOOL else "f"),
                  "shape or type "+k)
    c.require(np.isfinite(maps["plane"]).all() and np.isfinite(maps["slopes"]).all(),
              "nonfinite reference or motion")
    good = np.isfinite(maps["stereo"])
    fixed = good & maps["gs_valid"]
    common6 = good.copy()
    counts = {"stereo": int(good.sum())}
    for k in c.METHODS[1:]:
        c.require(np.array_equal(good, np.isfinite(maps[k])), "initial support changed")
        if k != "stereo":
            c.require(not np.any(abs(maps[k][good]-maps["stereo"][good]) > 2.501),
                      "update outside trust region")
        if k in UPDATES:
            usable = maps[k+"_usable"]
            c.require(np.array_equal(maps[k+"_valid"], maps["gs_valid"]) and
                      not (usable & ~maps["gs_valid"]).any(),
                      "refinement mismatch")
            common6 &= usable
            counts[k] = int(usable.sum())
        inside = orientation()(maps[k], maps["plane"], maps["slopes"], step=1.5)
        c.require(np.array_equal(inside, maps[k+"_inside"]), "orientation mismatch")
        if k in c.METHODS[:6]:
            common6 &= inside
            counts[k+"_inside"] = int(inside.sum())
    common = common6.copy()
    for k in c.METHODS[6:]:
        common &= maps[k+"_inside"] & np.isfinite(maps[k])
    counts.update(fixed=int(fixed.sum()), common=int(common.sum()))
    c.require(np.array_equal(fixed, maps["fixed"]) and np.array_equal(common, maps["common"])
              and np.array_equal(common6, maps["common6"]) and counts == result["counts"],
              "support mismatch")


def array_ids(arrays):
    return {k: identify(a) for k, a in arrays.items()}


def pack(arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **{k: arrays[k] for k in sorted(arrays)})
    return stream.getvalue()


def unpack(path, record, names):
    c.require(path.stat().st_size < 12_000_000, "oversized NPZ")
    raw = path.read_bytes()
    c.require(c.sha(raw) == record["sha256"], "changed "+path.name)
    with ZipFile(BytesIO(raw)) as data:
        files = data.infolist()
        c.require(len(files) == len(names) and {f.filename for f in files} == {k+".npy" for k in names}
                  and sum(f.file_size for f in files) < 12_000_000, "NPZ inventory")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        arrays = {k: data[k] for k in names}
    c.require(record["arrays"] == array_ids(arrays), "array identity")
    return arrays


def persist(path, payload):
    """Never replace completed files. Only extend a matching interrupted prefix."""
    path = c.clean(path)
    part = path.with_name(path.name+".part")
    if path.exists():
        c.require(not part.exists() and path.read_bytes() == payload, "existing artifact differs")
        return
    if part.exists():
        current = c.clean(part).read_bytes()
        c.require(payload.startswith(current), "interrupted prefix differs")
        with part.open("ab") as f:
            f.write(payload[len(current):])
    else:
        c.write(part, payload)
    part.rename(path)


def save_case(directory, b, sensor, result, arrays):
    maps = {k: a for k, a in arrays.items() if k != "images"}
    c.require(("images" in arrays) == (result["status"] == "ok"), "missing image digest")
    if maps:
        images = arrays["images"]
        c.require(images.shape == (2, N, N) and images.dtype.kind == "f", "wrong projection")
    audit(result, maps)
    public, table = summarize(b["position"], maps)
    paths = {"maps.npz": maps, "pressure.npz": table}
    artifacts = {}
    directory.mkdir(parents=True, exist_ok=True)
    for name, a in paths.items():
        raw = pack(a)
        persist(directory/name, raw)
        artifacts[name] = dict(sha256=c.sha(raw), arrays=array_ids(a))
    receipt = dict(binding=b, signature=c.sha(c.encode(b)), sensor=sensor, result=result,
                   projected_images_sha256=identify(arrays["images"]) if maps else None,
                   files=artifacts, **public)
    raw = c.encode(receipt)
    c.verify_receipt(json.loads(raw), b)
    c.require(len(raw) < 2_000_000, "receipt too large")
    persist(directory/"receipt.json", raw)


def read_case(directory, b):
    c.inventory(directory, c.MAP_FILES)
    path = directory/"receipt.json"
    c.require(path.stat().st_size < 2_000_000, "oversized receipt")
    raw = path.read_bytes()
    r = json.loads(raw)
    c.require(c.encode(r) == raw, "noncanonical receipt")
    c.verify_receipt(r, b)
    ok = r["result"]["status"] == "ok"
    maps = unpack(directory/"maps.npz", r["files"]["maps.npz"], MAPS if ok else set())
    table = unpack(directory/"pressure.npz", r["files"]["pressure.npz"], PRESSURE)
    audit(r["result"], maps)
    expected, original = summarize(b["position"], maps)
    c.require(c.encode(expected) == c.encode({k: r[k] for k in expected}) and
              array_ids(original) == array_ids(table), "incorrect beam summary")
    return r, raw
