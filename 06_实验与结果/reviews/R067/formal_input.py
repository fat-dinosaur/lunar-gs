"""R067 formal input binding. The only external artifact is a single supplied ZIP."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from hmac import digest
from itertools import product
import json
import os
from pathlib import Path
import struct
import sys
import zipfile

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_THREAD_LIMIT",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REP = ROOT/"06_实验与结果/replication/E021"
TOTAL = 13824
IDS = tuple(f"{i:05d}" for i in range(1, TOTAL+1))
VER = "E021/psf_affine_worlds/v1"
LEVELS = ("step", "mixed", "segments", "crater", "weak", "flat")
SHIFTS = (-1/64, 1/64, -1/8, 1/8, -3/8, 3/8)
NOISE = (2**-28, 2**-10)
BASES = tuple(product(LEVELS, SHIFTS, NOISE))
NAMES = ("a_inflated", "a_pair", "a_shared", "b_inflated", "b_main", "joint")
REV = "4016f01c0fc013792edbb9223756c0ce1e4901d7"
PINS = {"reveal": "ab920bdae04527ed2d09a95fd1db0183fa9b54a4a418491b4e848c2f657646c4",
        "proofs": "3cf6b1187b7cc6898ca6ff7bee06ff2d010b44af1bb15ed6d8f246e4bdf7625c"}


def sha(data):
    return sha256(data).hexdigest()


def encode(doc):
    return (json.dumps(doc, separators=(",", ":"), sort_keys=True,
                       ensure_ascii=True, allow_nan=False)+"\n").encode("ascii")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def check_code():
    for name, pin in {
        "a_check": "2d1499039649ffd30d95f7e0ddd4ab0ae772153979fe0c9b6bc1b393990d4be5",
        "b_check": "a8511b09efb106fb29ee13bb3e1efba14437eee381e79d1bbe7e50b6a85e8339",
        "review": "19b3307fe40ae4a1d977e68989e3bf4b483ce49209ef7a277301c726d2d27840",
    }.items():
        need(sha((HERE/(name+".py")).read_bytes()) == pin, name)


def registry():
    check_code()
    h, docs = {}, {}
    for name in ("reveal", "proofs", "input", "freeze", "commitment", "prediction"):
        raw = (REP/(name+".json")).read_bytes()
        h[name] = sha(raw)
        need(h[name] == PINS.get(name, docs.get("reveal", {}).get(name)), name+" pin")
        doc = docs[name] = json.loads(raw)
        need(name == "proofs" or encode(doc) == raw, name+" encoding")
    r, c, lock, pred = (docs[k] for k in ("reveal", "commitment", "freeze", "prediction"))
    need(set(r) == {"schema", "input", "commitment", "prediction", "seed_hex", "freeze"}
         and r["schema"] == "E021.reveal.1", "disclosure")
    master = bytes.fromhex(r["seed_hex"])
    need(len(master) == 32 and master != bytes(range(32)) and master.hex() == r["seed_hex"], "seed")
    need(c == dict(freeze=h["freeze"], groups=32, requests=TOTAL, schema="E021.commitment.1",
                   seed_sha256=sha(master)), "commitment")
    need(lock["schema"] == "E021.freeze.1" and lock["development"] is False
         and (lock["formal_groups"], lock["requests"], len(lock["sources"])) == (32, TOTAL, 19),
         "formal lock")
    modules = {}
    for name, pin in lock["sources"].items():
        f = ROOT/name
        need(f.resolve().is_relative_to(ROOT) and sha(f.read_bytes()) == pin, "source "+name)
        if f.parent == REP and f.name in ("predict21.py", "common21.py"):
            modules[f.name] = pin
        elif f.parent.name in ("psf_affine_cone", "psf_affine_dual", "psf_displacement",
                               "psf_affine_worlds", "psf_batch") and f.name != "custody.py":
            modules[f.parent.name+"/"+f.name] = pin
    need(len(modules) == 12, "prediction source set")
    need(tuple(pred["predictions"]) == IDS, "anonymous ID population")
    return docs, h, master, modules


def parameters(seed, g):
    stream = digest(seed, (VER+"/params/").encode()+bytes([g]), "sha256")
    sign = 2*(stream[0] % 2)-1
    u, v = (int.from_bytes(stream[i:i+2], "big") for i in (1, 3))
    return ((1024, 0), (1024+256*sign, 128*sign),
            (768+(u % 1024+1)//2, -128+(v % 512+1)//2))


def population(seed, info):
    # Use only the frozen *generation* primitive. All labels, calibration draws, pairing,
    # observation bounds, index assignment, packing and manifests are checked separately.
    sys.path.insert(0, str(ROOT/"04_月球数据"))
    from psf_affine_worlds.custody import _group
    sys.path.pop(0)
    from b_check import ref
    inventory, worlds, profiles = {}, sha256(), {}
    counts = Counter()
    max_noise = max_ideal = F(0)
    for group in range(32):
        params = parameters(seed, group)
        anchor = {}
        for case, row in enumerate(_group(seed, group)):
            base, arm = divmod(case, 3)
            level, d, eps = BASES[base]
            gain, bias = params[arm]
            meta = row["metadata"]
            need((row["group"], meta["group"], row["case"], row["base_case"], row["arm"],
                  row["level"], row["d"], row["eps"], row["g1024"], row["b1024"], row["g"], row["b"])
                 == (group, group, case, base, arm, level, d, eps, gain, bias, gain/1024, bias/1024),
                 ("truth key", group, case))
            flat = {k: v.tolist() if isinstance(v, ref.np.ndarray) else v for k, v in row.items()}
            worlds.update(encode(flat))
            scene = meta["scene"]
            amp = sum(abs(a) for a, _, _ in scene["modes"])
            need(all(amp <= t <= 262144-amp for t in scene["values262144"]), "radiance")
            need(anchor.setdefault(level, meta) == meta, "scene or noise changed")
            if arm == 0:
                common = [flat["y"], flat["base_ideal_z"], flat["base_dz"]]
            need(common == [flat["y"], flat["base_ideal_z"], flat["base_dz"]], "unpaired base")
            if level == "flat":
                need(not amp and len(set(scene["values262144"])) == 1, "nonconstant flat")
            for j, name in enumerate(("y", "z")):
                shift = 0 if not j else int(64*d)
                a, b = (1024, 0) if not j else (gain, bias)
                key = group, level, shift
                if key not in profiles:
                    profiles[key] = ref.ideal(scene, shift)
                for x, ideal, noise, val in zip(flat[name], flat["ideal_"+name],
                                                meta["noise4096"][j], profiles[key], strict=True):
                    need(type(noise) is int and abs(noise) <= 3072 and
                         (x*2**48).is_integer() and x == ideal+noise*eps/4096, "noise or lattice")
                    need((-1/8-eps <= x <= 11/8+eps) if j else (0 < x < 1), "reading range")
                    raw = a*val+b*ref.W
                    # Work in units 1/(1024*W), including one half quantization step.
                    scale = ref.W*1024
                    pad = (a*ref.W >> 34)+(scale >> 49)
                    err = abs(int(x*scale)-raw)
                    clean = abs(int(ideal*scale)-raw)
                    need(clean <= pad and err+pad <= int(eps*scale), "analytic response or noise")
                    max_ideal = max(max_ideal, F(clean, scale))
                    max_noise = max(max_noise, F(err+pad, int(eps*scale)))
                    counts["readings"] += 1
            for m in (4, 8):
                y, z = [flat[f][8-m:9+m] for f in ("y", "z")]
                raw = struct.pack("<"+"d"*(4*m+3), *y, *z, eps)
                inventory[group, case, m] = (group, base, arm, m, level, d, eps, gain, bias, y, z, raw)
                counts["outside_z"] += int(min(z) < 0 or max(z) > 1)
    need(len(inventory) == TOTAL and counts["readings"] == 235008 and len(profiles) == 1344,
         "incomplete generation")
    info.update(counts, max_noise_fraction=float(max_noise), max_ideal_delta=float(max_ideal),
                worlds=worlds.hexdigest(), analytic_profiles=len(profiles))
    return inventory


def bind(info):
    docs, h, seed, modules = registry()
    inv = population(seed, info)
    prefix = (VER+"/order/formal/32/").encode("ascii")
    by_rank = {digest(seed, prefix+bytes(k), "sha256"): k for k in inv}
    need(len(by_rank) == TOTAL, "rank collision")
    order = [by_rank[k] for k in sorted(by_rank)]
    index, payload, mapping = sha256(), sha256(), {}
    for ident, k in zip(IDS, order, strict=True):
        g, c, m = k
        mapping[ident] = dict(group=g, case=c, m=m)
        index.update(struct.pack("<HB", int(ident), 1+2*m))
        payload.update(inv[k][-1])
    image = sha(encode({"version": VER, "dev": False, "index.bin": index.hexdigest(),
                        "requests.bin": payload.hexdigest()}))
    assets = {"seed.bin": sha(seed), "mapping.json": sha(encode(mapping)), "worlds.jsonl": info["worlds"]}
    hidden = sha(encode(dict(version=VER, dev=False, group_count=32, image_pin=image, files=assets)))
    job = sha(encode(dict(schema="E021.isolated.1", dev=False, groups=32, image_pin=image,
                          prediction=modules, environment=docs["freeze"]["environment"])))
    need(docs["input"] == dict(dev=False, groups=32, image=image, private=hidden, job=job,
                               freeze=h["freeze"], commitment=h["commitment"], seed_sha256=sha(seed)),
         ("recreated input", image, hidden, job))
    pred = docs["prediction"]
    need(pred == dict(schema="E021.prediction.1", dev=False, groups=32, image_sha256=image,
                      job_sha256=job, predictions=pred["predictions"]), "prediction binding")
    info.update(registry=h, image=image, private=hidden, job=job, mapping=assets["mapping.json"],
                index=index.hexdigest(), requests=payload.hexdigest(), frozen_sources=19, job_sources=12)
    return inv, order, pred["predictions"], docs["proofs"]


def rows(path, info):
    inv, order, pins, proof = bind(info)
    combined, pairs = sha256(), sha256()
    size = 0
    unique, exact = {}, {}
    with Path(path).open("rb") as stream:
        stream.seek(0, 2)
        need(stream.tell() == proof["bytes"], "ZIP size")
        stream.seek(0)
        need(proof["asset"] == "proofs21.zip" and
             sha256_stream(stream) == proof["zip_sha256"], "ZIP digest")
        with zipfile.ZipFile(stream) as z:
            entry, = z.infolist()
            need(entry.filename == "predictions.jsonl" and entry.file_size == proof["jsonl_bytes"],
                 "unexpected ZIP inventory")
            with z.open(entry) as src:
                for ident, k in zip(IDS, order, strict=True):
                    wire = src.readline(1024*1024)
                    size += len(wire)
                    combined.update(wire)
                    request = inv[k][-1]
                    pin = pins[ident]
                    need(wire.endswith(b"\n") and sha(wire) == pin, ("wrong bytes", ident))
                    record = json.loads(wire)
                    need(encode(record) == wire and record["input_sha256"] == sha(request),
                         ("input binding", ident))
                    need(unique.setdefault(request, pin) == pin, ("duplicate prediction", ident))
                    exact.setdefault(request, 0)
                    exact[request] += 1
                    pairs.update(encode([ident, k, sha(request), pin]))
                    yield ident, inv[k][:-1], wire, pin, record["v"]
                need(not src.read(1), "extra row")
    need(combined.hexdigest() == proof["jsonl_sha256"] and size == proof["jsonl_bytes"], "JSONL")
    info.update(archive=proof, bindings=pairs.hexdigest(), distinct=len(unique),
                multiplicities=dict(sorted(Counter(exact.values()).items())))


def sha256_stream(stream):
    h = sha256()
    for piece in iter(lambda: stream.read(65536), b""):
        h.update(piece)
    return h.hexdigest()


def finish(outputs, write):
    need(not any(n.startswith(("psf_affine_cone", "psf_affine_dual", "psf_displacement",
                               "score21", "predict21", "scipy")) for n in sys.modules),
         "unexpected dependency")
    for name, data in outputs.items():
        path = HERE/name
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        need(path.read_bytes() == data, "different evidence "+name)
        print(name, sha(data))


def pretty(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")
