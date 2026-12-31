"""R405 独立算表。无实物调用仅 --test，实物两阶段另行授权。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
REV = P.parent.parent
START = "old row classic free photo open plane group pin no_anchor strict".split()
BASE = "group classic row pin free photo".split()
RUN = BASE + "freeze gray mean double mix".split()
BLOCKS = ("b0", "b1")
SHAPE = (384, 512)
FB = 733423.523692
LOCK = "bc5ed7d485be5f9e89c89b4ca971ffd1d8ab7cd91e49f50301a11efc0bf78afa"
REF = "7f60d0734b9a00c8ac56db21a36a2193b67e4ddb02d84360c476c094574a03ff"


def need(test, msg):
    if not test:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def lf(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def emit(path, doc):
    blob = json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode() + b"\n"
    if path.exists():
        need(path.read_bytes().replace(b"\r\n", b"\n") == blob, "frozen mismatch")
    else:
        with path.open("xb") as out:
            out.write(blob)
    print(path.name, sha(blob))


def decode(raw, dims, crop):
    f = io.BytesIO(raw)
    need(f.readline().strip() == b"Pf", "channel")
    w, h = map(int, f.readline().split())
    k = float(f.readline())
    offset = f.tell()
    need((w, h) == dims and np.isfinite(k) and k != 0, "size or scale")
    need(offset + 4*w*h == len(raw), "record length")
    x, y, nx, ny = crop
    need(0 <= x <= w-nx and 0 <= y <= h-ny, "crop")
    code = "<f4" if k < 0 else ">f4"
    # 从逻辑顶行向下，仅读取每行的目标子段。比例绝对值不用作乘数。
    d = np.vstack([np.frombuffer(raw, code, nx, offset + 4*((h-1-i)*w + x))
                   for i in range(y, y+ny)]).astype("f8")
    D = d + 209.059
    need(np.all(D > 0), "invalid disparity")
    return np.where(np.isposinf(d), np.nan, FB/D), offset, k


def reference(path):
    receipt = json.loads((REV/"R391/receipt.json").read_bytes())
    raw = path.read_bytes()
    need(sha(raw) == REF == receipt["sha256"] and len(raw) == receipt["bytes"], "reference")
    z, start, k = decode(raw, (2880, 1988), (1184, 802, 512, 384))
    need(k == receipt["scale"] and start == receipt["header"], "scale/header")
    return z


def count(a):
    return int(np.count_nonzero(a))


def mask4(a):
    # 等距也纳入，外部不可环绕借位。
    b = np.pad(a, 4)
    return np.logical_or.reduce([b[4+i:4+i+a.shape[0], 4+j:4+j+a.shape[1]]
                                 for i in range(-4, 5) for j in range(-4, 5)
                                 if i*i + j*j <= 16])


def gates(z, alpha):
    good = (z > 0) & np.isfinite(z)
    return (np.where(good & (alpha >= .5), z, np.nan),
            np.where(good & (alpha > 1e-6), z, np.nan))


def collect(root):
    lock = REV/"R403/predictions.json"
    need(lf(lock) == LOCK, "R403")
    files = json.loads(lock.read_bytes())["files"]
    used = {}

    def load(key, names):
        path = root/key
        need(path.resolve().is_relative_to(root.resolve()), "outside")
        raw = path.read_bytes()
        used[key] = sha(raw)
        need(files[key] == used[key], key)
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            return [f[k] for k in names.split()]

    def readout(key):
        z, a = load(key, "z alpha")
        need(z.shape == a.shape == (432, 2880), "frame")
        z, a = (v[34:418, 1184:1696].astype(float) for v in (z, a))
        need(np.isfinite(z+a).all() and np.array_equal(z > 0, a > 1e-6), "coverage")
        return gates(1000*z, a)

    p = {}
    for arm in START:
        D, source = load(arm+"/direct.npz", "D source")
        ids, xyz, gray = load(arm+"/seed.npz", "id xyz gray")
        ok = np.isfinite(D)
        need(ok.shape == source.shape == SHAPE and np.array_equal(ids, np.flatnonzero(ok)), "slots")
        z = np.full(SHAPE, np.nan)
        z.flat[ids] = xyz[:, 2].astype(float)*1000
        need(np.all(z[ok] > 0) and np.allclose(FB/z[ok], D[ok], rtol=0, atol=.002), "meters")
        p[arm+".center"] = (z, z)
        p[arm+".zero"] = readout(arm+"/initial_left.npz")
        if arm == "old":
            O = ok
            need(count(O) == 50836, "old")
        need(np.array_equal(z[O], p["old.center"][0][O]), "O changed")
        if arm == "classic":
            classic = D.astype(float)
        if arm == "group":
            accepted = (source >= 0) & (source <= 7)
            need(count(accepted) == 5855 and np.array_equal(source == 8, ~O & ~accepted), "source")
            changed = np.abs(D.astype(float)-classic) > .5
            dn = gray.reshape(SHAPE).astype(float)*256 - .5
            need(np.min(dn)>=0 and np.max(dn)<=255 and np.array_equal(dn,np.rint(dn)), "gray not DN")
            dn = np.rint(dn)
    for arm in RUN:
        for b in BLOCKS:
            p[arm+"."+b] = readout(b+"/"+arm+"/final_left.npz")
    need(len(used) == 55 and len(p) == 44, "completeness")
    near = mask4(O)
    m = dict(all=np.ones_like(O), O=O, H=~O, near=~O & near, far=~O & ~near,
             accept=accepted, fallback=~O & ~accepted, change=~O & changed)
    pair = dict(all=m["all"][:, 4:], OO=O[:, 4:] & O[:, :-4], HH=~(O[:, 4:] | O[:, :-4]),
                high=np.abs(dn[:, 4:]-dn[:, :-4]) >= 40)
    doc = dict(predictions=LOCK, code=lf(Path(__file__)), plan=lf(P.parent/"PLAN.md"),
               files=len(used), layers={k: count(v) for k, v in m.items()},
               horizontal4={k: count(v) for k, v in pair.items()},
               answers={k: [[count(np.isfinite(q)), sha(q.astype("<f8").tobytes())]
                            for q in parts] for k, parts in p.items()})
    return doc, p, m, pair


def summary(delta, use):
    v = delta[use]
    n = v.size
    ok = np.isfinite(v)
    misses = n-count(ok)
    err = abs(v[ok])
    return dict(n=n, passed=count(err <= 10), missing=misses,
                cap100=(float(np.minimum(err, 100).sum()) + misses*100)/n if n else None,
                mae=float(err.mean()) if err.size else None)


def move(a, b, use):
    good_a, good_b = abs(a) <= 10, abs(b) <= 10
    gain, lose = use & good_b & ~good_a, use & good_a & ~good_b
    return dict(gain=count(gain), lose=count(lose), net=count(gain)-count(lose),
                from_missing=count(gain & ~np.isfinite(a)), to_missing=count(lose & ~np.isfinite(b)),
                both=count(use & np.isfinite(a) & np.isfinite(b)))


def strong(a, b):
    margin = min(a)-max(b)
    gap = max(max(a)-min(a), max(b)-min(b))
    return dict(margin=margin, required_over=gap, win=margin > gap)


def compare(z, pred, m, pair):
    v = np.isfinite(z)
    need(count(v & m["O"]) == 50380 and count(v & m["H"]) == 145316, "R counts")
    edge = lambda a: a[:, 4:] - a[:, :-4]
    dz = edge(z)
    point = {k: a & v for k, a in m.items()}
    line = {k: a & np.isfinite(dz) for k, a in pair.items()}
    err = {k: a-z for k, a in pred.items()}
    rows = {}
    for key, x in err.items():
        e = edge(pred[key])-dz
        rows[key] = {**{k: summary(x, a) for k, a in point.items()},
                     **{"x4_"+k: summary(e, a) for k, a in line.items()},
                     "O_lost": move(err["old.center"], x, point["O"])["lose"]}

    def step(a, b):
        return {k: move(err[a], err[b], point[k]) for k in ("H", "O", "near", "far", "accept", "change")}

    def passes(k):
        return rows[k]["H"]["passed"]

    def pairpasses(arm):
        return [passes(arm+"."+b) for b in BLOCKS]

    def protect(a, b):
        d = {k: rows[b][k]["cap100"]-rows[a][k]["cap100"]
             for k in ("all", "O", "H", "x4_all", "x4_OO", "x4_HH", "x4_high")}
        d["O_lost"] = rows[b]["O_lost"]-rows[a]["O_lost"]
        return dict(delta=d, passed=all(t <= 0 for t in d.values()))

    flows, trials = {}, {}
    for s in START:
        flows[s+".center/zero"] = step(s+".center", s+".zero")
    for arm in RUN:
        origin = arm if arm in BASE else "group"
        fixed = [origin+".center", origin+".zero"]
        for b in BLOCKS:
            for name in fixed:
                flows[name+"/"+arm+"."+b] = step(name, arm+"."+b)
        flows[arm+".b0/b1"] = step(arm+".b0", arm+".b1")
        x = pairpasses(arm)
        trials[arm] = dict(H=x, gap=abs(x[1]-x[0]), both_up=min(x) > max(map(passes, fixed)),
                           versus={k: strong(x, [passes(k)]) for k in fixed})
    for a in BLOCKS:
        for b in BLOCKS:
            flows["double."+a+"/mix."+b] = step("double."+a, "mix."+b)
    mix = pairpasses("mix")
    wins = {s: strong(mix, pairpasses(s)) for s in ("group", "freeze", "gray", "mean", "double")}
    wins.update(trials["mix"]["versus"])
    guard = {s+"/mix."+b: protect(s, "mix."+b) for b in BLOCKS
             for s in ("group.zero", "double.b0", "double.b1")}
    win = all(x["win"] for x in wins.values())
    safe = all(x["passed"] for x in guard.values())
    return dict(measure=rows, changes=flows, trials=trials,
                mix=dict(wins=wins, guard=guard, strong=win, protected=safe, passes=win and safe,
                         complete_O=all(rows["mix."+b]["O_lost"] == 0 for b in BLOCKS)))


def selftest():
    # 小图 4x3 顶行 [0,-20,7,4]，中行 [11,+∞,8,9]，底行 [3,2,1,0]。
    chart = np.array([[0, -20, 7, 4], [11, np.inf, 8, 9], [3, 2, 1, 0]])
    for flag, fmt in [(b"-0.25", "<f4"), (b"+3", ">f4")]:
        raw = b"Pf\n4 3\n"+flag+b"\n"+chart[::-1].astype(fmt).tobytes()
        z, offset, _ = decode(raw, (4, 3), (1, 0, 2, 2))
        need(z[0, 0] == FB/189.059 and np.isnan(z[1, 0]) and z[1, 1] == FB/217.059, "PFM")
        for bad in [raw[:-1], raw+b"!", raw.replace(b"Pf", b"PF"), raw.replace(flag, b"0")] + [
                raw[:offset+4*5]+np.array([q], dtype=fmt).tobytes()+raw[offset+4*6:]
                for q in (np.nan, -np.inf, -210)]:
            try:
                decode(bad, (4, 3), (1, 0, 2, 2))
            except ValueError:
                continue
            raise AssertionError("invalid PFM accepted")
    a, b = gates(np.array([1000., 1010., 1., 0.]), np.array([.5, .49, 1e-6, 1.]))
    need(count(np.isfinite(a)) == 1 and count(np.isfinite(b)) == 2 and a[0] == 1000, "alpha")
    use = np.array([True, True, True, False])
    d1, d2 = np.array([0., 11., 125., 0.]), np.array([np.nan, -10., -125., 0.])
    need(summary(d2, use)["cap100"] == 70 and summary(d2, use)["passed"] == 1, "cap")
    need(move(d1, d2, use) == dict(gain=1, lose=1, net=0, from_missing=0, to_missing=1, both=2), "net")
    q = np.zeros((6, 9), bool)
    q[0, 0] = True
    need(mask4(q)[0, 4] and not mask4(q)[1, 4] and not mask4(q)[0, -1], "boundary")
    need(not strong([9, 12], [6, 6])["win"] and strong([9, 12], [5, 5])["win"], "strict")
    print("manual checks OK")


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("test", "pre", "score"):
        mode.add_argument("--"+action, action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--ref", type=Path)
    for name in ("seal", "release", "prelock"):
        cli.add_argument("--"+name)
    args = cli.parse_args()
    selftest()
    if args.test:
        return
    if args.score:
        need(args.ref and args.seal and args.release and args.prelock, "need approved hashes")
        for name, digest in (("seal", args.seal), ("release", args.release)):
            need(lf(P.parent/(name+".json")) == digest, name)
        need(lf(P/"pre.json") == args.prelock, "prelock")
    else:
        need(args.ref is None, "no reference in pre")
    doc, pred, layers, edges = collect(args.root)
    if args.pre:
        emit(P/"pre.json", doc)
        return
    need(doc == json.loads((P/"pre.json").read_bytes()), "changed answers")
    z = reference(args.ref)
    stats = dict(pre=args.prelock, seal=args.seal, release=args.release, reference=REF)
    for j, gate in enumerate(("main", "secondary")):
        stats[gate] = compare(z, {k: v[j] for k, v in pred.items()}, layers, edges)
    emit(P/"score.json", stats)


if __name__ == "__main__":
    main()
