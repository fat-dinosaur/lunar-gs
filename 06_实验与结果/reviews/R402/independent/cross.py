"""R402 第二路。只读固定的预测，先验收封存，再凭双锁作参考左芯复算。"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import struct

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import psutil
proc = psutil.Process()
proc.cpu_affinity([proc.cpu_affinity()[0]])
import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
ROLES = "old row classic free photo open plane group pin no_anchor strict".split()
PRIMARY = ("classic.direct", "group.direct", "classic.main", "group.main")
SHAPE = (384, 512)
CORE = np.s_[34:418, 1184:1696]
F, B, OFFSET = 4161.221, 176.252, 209.059
MANIFEST = "6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d"
PLAN = "9f0225dee33171c2d97360133a995af3bbe03e35e4b3cf584900abacc67a8286"
RECEIPT = "6d1121a4e37578553aff9538d0879f33d82dac88e3b61df9f58a206b028d960c"


def check(condition, why):
    if not condition:
        raise ValueError(why)


def count(mask):
    return int(np.count_nonzero(mask))


def digest(b):
    return sha256(b).hexdigest()


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def locked(path, expected, text=False):
    check(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(), "path")
    payload = lf(path) if text else path.read_bytes()
    check(digest(payload) == expected, "SHA256 " + path.name)
    return payload


def parse(stream, dims, crop, head, scale):
    """只解码左核。PFM 第一条数据行在底部，比例绝对值不乘视差。"""
    w, h = dims
    l, t, r, b = crop
    check(0 <= l < r <= w and 0 <= t < b <= h, "crop")
    check(stream.readline(64).strip() == b"Pf", "Pf")
    check(tuple(map(int, stream.readline(64).split())) == dims, "w,h")
    s = float(stream.readline(64))
    check(s == scale and np.isfinite(s) and s != 0 and stream.tell() == head, "scale/header")
    check(stream.seek(0, 2) == head + 4*w*h, "length")
    floats = struct.Struct(("<" if s < 0 else ">") + str(r-l) + "f")
    d = np.empty((b-t, r-l))
    for y in range(t, b):
        stream.seek(head + 4*((h-y-1)*w + l))
        d[y-t] = floats.unpack(stream.read(floats.size))
    check(np.all(d > -OFFSET), "NaN, -inf or D<=0")
    return np.where(np.isposinf(d), np.nan, (F*B)/(d+OFFSET))


def reference(root, o):
    info = json.loads(locked(REV/"R391/receipt.json", RECEIPT, True))
    raw = locked(root/"R391/disp0.pfm", info["sha256"])
    check(len(raw) == info["bytes"], "size")
    z = parse(BytesIO(raw), (2880, 1988), (1184, 802, 1696, 1186), info["header"], info["scale"])
    valid = np.isfinite(z)
    check((count(o & valid), count(~o & valid), count(~valid)) ==
          (50380, 145316, info["plus_inf"]), "fixed denominators")
    return z


def strata(o):
    # 整格闭圆，逐偏移并，不依赖距离变换及其同距约定。
    near = np.zeros_like(o)
    surround = np.pad(o, 4)
    ny, nx = o.shape
    for y in range(9):
        for x in range(9):
            if (y-4)**2+(x-4)**2 <= 16:
                near |= surround[y:y+ny, x:x+nx]
    return {"all": np.ones_like(o), "O": o, "H": ~o, "near": near & ~o, "far": ~near}


def root_z(role, p, seed, o, old):
    d, src = p["D"], p["source"]
    valid = np.isfinite(d)
    check(d.shape == o.shape == src.shape and np.all(d[valid] > 0) and
          not np.isinf(d).any() and np.array_equal(valid, src != -1), "domain")
    check(np.array_equal(src == -2, o) and np.allclose(d[o], old[o], rtol=0, atol=1e-10),
          "old altered")
    if role in ("old", "row", "classic", "free"):
        check(np.all(src[valid & ~o] == 9), "direct role")
    else:
        check(np.all((src[~o] >= -1) & (src[~o] <= 8)), "nomination")
    if role == "no_anchor":
        check(not np.isin(src, [0, 1, 3]).any(), "anchor")
    if role != "strict":
        check(np.array_equal(valid, o if role == "old" else np.ones_like(o)), "coverage")
    slots = seed["id"]
    check(slots.dtype.kind == "i" and np.array_equal(slots, np.flatnonzero(valid)), "slot")
    check(np.array_equal(seed["born"], ~o[valid]) and np.all(seed["parent"] == -1), "lineage")
    x, y, z = seed["xyz"].T
    v, u = divmod(slots, o.shape[1])
    check(np.all((z > .21) & (z < 120)), "Z range")
    for actual, target in ((F*x/z+1445.077, 1184+u), (F*y/z+216.186, 34+v),
                           (F*(x-B/1000)/z+1654.136, u+1184+OFFSET-d[valid]),
                           (F*(B/1000)/z, d[valid])):
        check(np.max(abs(actual-target)) <= 1e-8, "projection")
    mm = np.full(o.shape, np.nan)
    mm.flat[slots] = z*1000
    check(np.allclose(mm, p["z"]*1000, atol=1e-9, rtol=0, equal_nan=True), "z vs D")
    return mm


def cuts(z, opacity):
    return {k: np.where(m, z*1000, np.nan) for k, m in
            (("", opacity >= .5), ("_loose", opacity > 1e-6))}


def view(arr, n):
    a, z, mass = arr["alpha"], arr["z"], arr["mass"]
    check(a.shape == z.shape == (432, 2880) and mass.shape == (n,), "view shape")
    check(np.all((a >= 0) & (a <= 1)) and np.all(np.isfinite(z)) and
          np.all((z > 0) == (a > 1e-6)) and np.all(z >= 0), "alpha,z")
    check(abs(mass.sum() - a[CORE].sum()) <= 1e-4 and np.all(mass >= 0), "mass")
    return cuts(z[CORE], a[CORE])


def packet(packet_root, index, rel):
    payload = locked(packet_root/rel, index[rel])
    return np.load(BytesIO(payload), allow_pickle=False)


def signature(z):
    valid = np.isfinite(z)
    return {"answers": count(valid), "sha256": digest(valid.tobytes() + z[valid].astype("<f8").tobytes())}


def predictions(root):
    locked(REV/"R402/PLAN.md", PLAN, True)
    index = json.loads(locked(REV/"R401/manifest.json", MANIFEST, True))["files"]
    support = "a351d823c9a7b41afc9c851ff902ff1d26b5c2487e1062411c83468f958578b0"
    doc = json.loads(locked(REV/"R384/support.json", support, True))["proposals"]
    with packet(root/"R384", {"proposals.npz": doc["sha256"]}, "proposals.npz") as f:
        code = f["code16"]
    check(code.shape == SHAPE and code.dtype.str == "<i2", "code")
    o = code != -3360
    check(count(o) == 50836 and count(o & (code <= 0)) == 529, "O")
    old = code/16 + OFFSET
    depths, details, kept = {}, {}, {}
    base = root/"R401"
    for role in ROLES:
        with packet(base, index, role+"/direct.npz") as p, packet(base, index, role+"/seed.npz") as s:
            z = root_z(role, p, s, o, old)
            n = len(s["id"])
            d, source = p["D"], p["source"]
            if role in ("classic", "free", "group"):
                kept[role] = d
            if role == "group":
                signed = source.copy()
                gray = s["gray"].reshape(SHAPE)*256 - .5
                check(np.all((gray == np.rint(gray)) & (gray >= 0) & (gray <= 255)), "gray")
            if role in ("pin", "strict"):
                available = (signed != 8) if role == "strict" else np.ones_like(o)
                check(np.array_equal(np.isfinite(d), available) and
                      np.array_equal(d[available], kept["group"][available]) and
                      np.array_equal(source[available], signed[available]), "paired role")
            if (source == 8).any():
                fallback = kept["free" if role == "no_anchor" else "classic"]
                check(np.array_equal(d[source == 8], fallback[source == 8]), "fallback")
            # 真正按中心 Z 计分，对照 D 换算，后续还核对通过集合。
            key = role+".direct"
            details[key] = F*B/d
            depths[key] = z
        for band in (("main", "small") if role in ("group", "pin") else ("main",)):
            with packet(base, index, f"{role}/{band}_left.npz") as f:
                for suffix, dep in view(f, n).items():
                    depths[role+"."+band+suffix] = dep
    layers = strata(o)
    layers["accepted"] = (~o) & (signed >= 0) & (signed < 8)
    layers["fallback"] = signed == 8
    layers["changed"] = (~o) & (abs(kept["group"]-kept["classic"]) > .5)
    check(len(depths) == 37, "prediction count")
    pre = dict(script=digest(lf(Path(__file__))), plan=PLAN, manifest=MANIFEST,
               proposals=doc["sha256"], files_checked=1+22+13,
               masks={k: [count(m), digest(m.tobytes())] for k, m in layers.items()},
               predictions_mm={k: signature(z) for k, z in depths.items()},
               direct_from_D_mm={k: signature(z) for k, z in details.items()})
    return pre, depths, layers, details, gray


def status(pred, truth):
    # 仅在有效参考域汇总。0 未答、1 超差、2 通过。
    return np.isfinite(pred).astype(np.int16) + (abs(pred-truth) <= 10)


def stats(pred, truth, mask, edge=False):
    ref = mask & np.isfinite(truth)
    good = ref & np.isfinite(pred)
    diff = pred[good] - truth[good]
    delta = np.abs(diff)
    n, miss = count(ref), count(ref & ~good)
    row = dict(full=count(mask), ref=n, answers=len(diff), miss=miss, ok=count(delta <= 10),
               cap100_mm=float((np.minimum(delta, 100).sum()+miss*100)/n) if n else None,
               mae_mm=float(delta.mean()) if delta.size else None,
               signed_mm=float(diff.mean()) if delta.size else None,
               near_gt100=count(diff < -100), far_gt100=count(diff > 100))
    if edge:
        row["reversed"] = count((abs(truth[good]) > 10) & (pred[good]*truth[good] <= 0))
    return row


def dx(z):
    return z[:, 4:] - z[:, :-4]


def edge_masks(o, gray):
    a, b = o[:, :-4], o[:, 4:]
    return {"all": np.ones_like(a), "OO": a & b, "HH": ~(a | b), "mixed": a ^ b,
            "contrast": abs(dx(gray.astype(np.int16))) >= 40}


def transitions(states, ref):
    # 四位三进制，次序为 classic.direct, group.direct, classic.main, group.main。
    index = np.zeros(ref.shape, np.int16)
    for key in PRIMARY:
        index = 3*index + states[key]
    hist = np.bincount(index[ref], minlength=81).reshape((3,)*4)
    return {''.join(map(str, ix)): int(hist[ix]) for ix in zip(*np.nonzero(hist))}


def evaluate(depths, layers, details, gray, truth):
    results = {"points": {}, "dx4": {}, "old_loss": {}, "joint": {}}
    valid, o = np.isfinite(truth), layers["O"]
    states = {k: status(z, truth) for k, z in depths.items()}
    legacy = (states["old.direct"] == 2) & o & valid
    results["old_ok"] = count(legacy)
    out = edge_masks(o, gray)
    t = dx(truth)
    for key, z in depths.items():
        scores = states[key]
        if key in details:
            other = details[key]
            check(np.array_equal(scores[valid], status(other, truth)[valid]), "center/D threshold")
            check(np.array_equal(status(dx(z), t), status(dx(other), t)), "center/D edge")
        results["points"][key] = {k: stats(z, truth, use) for k, use in layers.items()}
        delta = dx(z)
        results["dx4"][key] = {k: stats(delta, t, use, True) for k, use in out.items()}
        results["old_loss"][key] = {"miss": count(legacy & (scores == 0)),
                                    "wrong": count(legacy & (scores == 1))}
    for key, use in layers.items():
        results["joint"][key] = transitions(states, use & valid)
    return results


def artificial():
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("accepted invalid input")

    for endian, scale in [("<", -2.), (">", 2.)]:
        hdr = f"Pf\n4 2\n{scale}\n".encode()
        pack = struct.Struct(endian+"8f").pack

        def load(value, dims=(4, 2), extra=b""):
            data = hdr + pack(np.nan, 0., 2., value, -np.inf, -1., np.inf, 3.) + extra
            return parse(BytesIO(data), dims, (1, 0, 4, 2), len(hdr), scale)

        np.testing.assert_equal(load(4.), F*B/(np.array([[-1., np.nan, 3.], [0., 2., 4.]])+OFFSET))
        for x in (-210., np.nan, -np.inf):
            reject(lambda: load(x))
        reject(lambda: load(1., extra=b"0"))
        reject(lambda: load(1., (2, 4)))

    alpha = np.array([.5, .4999, .000001, .0000011])
    readings = cuts(np.ones(4), alpha)
    np.testing.assert_equal(readings[""], [1000., np.nan, np.nan, np.nan])
    np.testing.assert_equal(readings["_loose"], [1000., 1000., np.nan, 1000.])
    true = np.array([1., 2., 3., 5., np.nan, -25., 21.])
    trial = np.array([11., -8., 104., np.nan, 4., 0., -80.])
    use = np.ones(7, bool)
    m = stats(trial, true, use, True)
    check((m["ref"], m["answers"], m["ok"], m["cap100_mm"], m["reversed"]) ==
          (6, 5, 2, 345/6, 2), "cuts+denominator")
    a = np.zeros((2, 7), bool)
    a[0, 0] = True
    layers = strata(a)
    check(layers["near"][0, 4] and layers["far"][1, 4] and layers["far"][0, 6], "closed disk")
    bright = np.zeros_like(a, dtype=np.uint8)
    bright[0, 0] = 240
    bright[0, 4] = 200
    check(count(edge_masks(a, bright)["contrast"]) == 1, "signed DN")
    expected = {"2012": 1, "0221": 1}
    tests = {k: np.array(v) for k, v in zip(PRIMARY, [[2, 0], [0, 2], [1, 2], [2, 1]])}
    check(transitions(tests, np.ones(2, bool)) == expected, "joint")
    o = np.array([[True, False, True]])
    d = np.array([[OFFSET-1., np.nan, OFFSET+2.]])
    p = {"D": d, "z": F*B/(1000*d), "source": np.array([[-2, -1, -2]])}
    slots = np.array([0, 2])
    z = p["z"][o]
    xyz = np.stack([(slots+1184-1445.077)*z/F, (34-216.186)*z/F, z], axis=1)
    seed = dict(id=slots, xyz=xyz, parent=-np.ones(2), born=np.zeros(2))
    np.testing.assert_equal(root_z("old", p, seed, o, d), 1000*p["z"])
    reject(lambda: root_z("old", p, dict(seed, id=slots[::-1]), o, d))
    reject(lambda: root_z("old", p, dict(seed, xyz=xyz*1000), o, d))
    print("synthetic cross-checks OK")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--pre", type=Path)
    mode.add_argument("--score", type=Path)
    parser.add_argument("--locks", nargs=2, metavar=("SEAL_SHA256", "RELEASE_SHA256"))
    args = parser.parse_args()
    if args.test:
        artificial()
        return
    check(bool(args.score) == bool(args.locks), "two external lock digests required only for scoring")
    path = HERE/("pre.json" if args.pre else "score.json")
    check(not path.exists(), "no overwrite")
    if args.score:
        for name, expected in zip(("seal.json", "release.json"), args.locks, strict=True):
            locked(HERE.parent/name, expected, True)
    pre, depths, layers, details, gray = predictions(args.pre or args.score)
    result = pre
    if args.score:
        check(json.loads(lf(HERE/"pre.json")) == pre, "pre changed")
        truth = reference(args.score, layers["O"])
        result = dict(locks=args.locks, receipt=RECEIPT, pre=digest(lf(HERE/"pre.json")),
                      **evaluate(depths, layers, details, gray, truth))
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1), file=f)
    print(path.name, digest(lf(path)), "peak bytes", proc.memory_info().peak_wset)


if __name__ == "__main__":
    main()
