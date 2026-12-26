"""Private E021 world construction. No entropy source, prediction or other batch access."""
from copy import deepcopy
import hmac
from itertools import product
import struct

import numpy as np

from psf_batch.custody import _paths, _put, _match, _seed
from psf_pairs import EPSILONS, LEVELS, SHIFTS, generate
from psf_pairs._truth import _S, _RADIANCE, _step, _sincos, _transfer
from .public import (INDEX, VERSION, directory, encode, ids, inventory, manifest, pinned,
                     read, require, sha, verify_inputs)

_PRIVATE = ("seed.bin", "worlds.jsonl", "mapping.json", "manifest.json")
_DEN = _RADIANCE*_S
_Q = 1 << 48
_EXPECTED = tuple(product(LEVELS, SHIFTS, EPSILONS))


def _parameters(master, group):
    """Codes in 1/1024. One sign and two independent quantized uniforms per group."""
    message = (VERSION+"/params/").encode("ascii") + bytes([group])
    flag, u, v = struct.unpack(">BHH", hmac.digest(master, message, "sha256")[:5])
    s = 1 if flag & 1 else -1
    return ((1024, 0), (1024+s*256, s*128),
            (768+((u & 1023)+1)//2, -128+((v & 511)+1)//2))


def _order(master, dev, group_count):
    mode = "dev" if dev else "formal"
    prefix = f"{VERSION}/order/{mode}/{group_count}/".encode("ascii")
    keys = product(range(group_count), range(216), (4, 8))
    ranking = [(hmac.digest(master, prefix+bytes(k), "sha256"), k) for k in keys]
    require(len({v for v, _ in ranking}) == len(ranking), "rank collision")
    return [k for _, k in sorted(ranking)]


def _prequantized(scene, shift64):
    """Recombine upstream integer PSF kernels before the single 2^-48 rounding."""
    codes = scene["values262144"]
    edges = list(zip(scene["edges64"], _jumps(codes), strict=True))
    waves = [(a*_transfer(w), w, p) for a, w, p in scene["modes"]]
    output = []
    for i in range(-8, 9):
        x = 64*i+shift64
        value, derivative = codes[0]*_S, 0
        for edge, delta in edges:
            mass, density = _step(x-edge)
            value += delta*mass
            derivative += delta*density
        for weight, w, p in waves:
            sine, cosine = _sincos(w*x+64*p, 128*64)
            value += weight*cosine//_S
            derivative -= weight*w*sine//(128*_S)
        output.append((value, derivative))
    return output


def _jumps(codes):
    return (b-a for a, b in zip(codes, codes[1:]))


def _affine(values, gain, offset):
    """Integer division rounds half up (toward +infinity), also for negative z."""
    denominator = _DEN*1024

    def quant(x):
        return ((x*_Q+denominator//2)//denominator)/_Q

    return (np.array([quant(gain*v+offset*_DEN) for v, _ in values]),
            np.array([quant(gain*dv) for _, dv in values]))


def _group(master, group):
    rows = generate(master, group)
    require(len(rows) == len(_EXPECTED) == 72, "wrong upstream cardinality")
    parameters = _parameters(master, group)
    for base, (row, identity) in enumerate(zip(rows, _EXPECTED, strict=True)):
        require((row["level"], row["d"], row["eps"]) == identity
                and row["metadata"]["group"] == group, "wrong upstream order")
        raw = _prequantized(row["metadata"]["scene"], int(64*row["d"]))
        noise = np.asarray(row["metadata"]["noise4096"][1], dtype=float)*(row["eps"]/4096)
        for arm, (gain, offset) in enumerate(parameters):
            ideal, derivative = _affine(raw, gain, offset)
            z = ideal+noise
            if arm == 0:
                require(np.array_equal(ideal, row["ideal_z"]) and np.array_equal(z, row["z"])
                        and np.array_equal(derivative, row["dz"]), "control mismatch")
            yield dict(row, group=group, case=3*base+arm, base_case=base, arm=arm,
                       g=gain/1024, b=offset/1024, g1024=gain, b1024=offset,
                       base_ideal_z=row["ideal_z"], base_dz=row["dz"],
                       ideal_z=ideal, dz=derivative, z=z)


def _materialize(master, dev, group_count, *, expose=False):
    names = ids(group_count, dev)
    _seed(master, dev)
    order = _order(master, dev, group_count)
    mapping = {key: dict(group=g, case=c, m=m) for key, (g, c, m) in zip(names, order, strict=True)}
    worlds, requests, truth = bytearray(), {}, {}
    # Retain at most one upstream group during generation. Only reveal retains truth arrays.
    for g in range(group_count):
        for row in _group(master, g):
            worlds.extend(encode({k:v.tolist() if isinstance(v, np.ndarray) else v
                                  for k, v in row.items()}))
            for m in (4, 8):
                k = (g, row["case"], m)
                sl = slice(8-m, 9+m)
                requests[k] = (row["y"][sl].astype("<f8", copy=False).tobytes()
                               + row["z"][sl].astype("<f8", copy=False).tobytes()
                               + struct.pack("<d", row["eps"]))
                if expose:
                    truth[k] = dict(deepcopy(row), m=m)
    index = b"".join(INDEX.pack(i, 2*k[2]+1) for i, k in enumerate(order, 1))
    data = b"".join(requests[k] for k in order)
    public = {"index.bin": index, "requests.bin": data, "manifest.json": manifest(dev, index, data)}
    hidden = {"seed.bin": master, "mapping.json": encode(mapping), "worlds.jsonl": bytes(worlds)}
    hidden["manifest.json"] = encode(dict(
        version=VERSION, dev=dev, group_count=group_count, image_pin=sha(public["manifest.json"]),
        files={name: sha(value) for name, value in hidden.items()}))
    records = {key: truth[k] for key, k in zip(names, order, strict=True)} if expose else {}
    return hidden, public, records


def create(master, private, images, *, dev, group_count, approved):
    ids(group_count, dev)
    require(type(approved) is bool, "expected Boolean approved")
    if not dev and not approved:
        raise PermissionError("formal creation requires approved=True")
    _seed(master, dev)
    p, q = _paths(private, images, new=True)
    hidden, public, _ = _materialize(master, dev, group_count)
    p.mkdir(mode=0o700, parents=True, exist_ok=False)
    q.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path, files in ((p, hidden), (q, public)):
        for name, blob in files.items():
            if name != "manifest.json":
                _put(path/name, blob)
    for path, files in ((p, hidden), (q, public)):
        _put(path/"manifest.json", files["manifest.json"])
    pins = sha(hidden["manifest.json"]), sha(public["manifest.json"])
    del hidden, public
    verify(p, q, *pins, dev=dev, group_count=group_count)
    return pins


def replay(private, private_pin, *, dev, group_count, expose=False):
    ids(group_count, dev)
    path = directory(private)
    inventory(path, _PRIVATE)
    pinned(path, private_pin)
    hidden, public, records = _materialize(read(path/"seed.bin", 32), dev, group_count, expose=expose)
    _match(path, hidden)
    return public, records


def verify(private, images, private_pin, image_pin, *, dev, group_count):
    p, q = _paths(private, images)
    verify_inputs(q, image_pin, dev=dev, group_count=group_count)
    public, _ = replay(p, private_pin, dev=dev, group_count=group_count)
    require(sha(public["manifest.json"]) == image_pin, "inconsistent public pin")
    _match(q, public)
