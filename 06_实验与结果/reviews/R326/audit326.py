"""R326, T11 only. Reuse R306 gate, retain in-memory edges, export aggregates only."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import io
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1]/"records"
OLD_N = dict(A=45822, B=3841, C=18118)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y, msg):
    need(np.allclose(x, y, atol=1.e-8, rtol=1.e-10), msg)


def pin(path, digest):
    need(sha256(path.read_bytes()).hexdigest() == digest, path.name)


def setup(old, run):
    pin(HERE/"PLAN.md", "8054d95fe5ded491ec7bfa183d513b52293cbec09dc84311f568adc26525b3a4")
    pin(HERE/"BOUND.md", "8e3773ee0e1a0b0bbc0da6e4d9df875227f6bb218aabc5a4779c25c70575d545")
    pin(old/"SHA256SUMS", "876785ce46391c0c983dadf912e7ffcf26e476cab809c3ed861970cdb6314b6d")
    pins = {file: h for h, file in (s.split("  ") for s in (old/"SHA256SUMS").read_text().splitlines())}
    for name in ["locked.py", "audit.py", "split.py", "light30.py", "light30.csv"]:
        pin(old/name, pins[name])
    sys.path.insert(0, str(old))
    import locked
    import light30
    sys.path.pop(0)
    for name in ("locked", "audit", "split", "light30"):
        need(Path(sys.modules[name].__file__).resolve() == old/(name+".py"), name)
    manifest = REC/"E059/manifest.json"
    pin(manifest, "5858adfaad36539fe9e6506efc304e5fbb70f39cd66cb5dc701092431822f0dd")
    sources = locked.read(manifest)["inputs"]
    for p in [REC/"E059/predictions.json", REC/"E042/scores.json", REC/"E044/predictions.json",
              *(HERE.parent/"R278"/f for f in ("terrain278.py", "reader1.json", "reader2.json"))]:
        pin(p, sources[p.relative_to(HERE.parents[2]).as_posix()])
    sys.path.insert(0, str(HERE.parent/"R278"))
    import terrain278
    sys.path.pop(0)
    need(Path(terrain278.__file__).resolve() == HERE.parent/"R278/terrain278.py", "labels")
    cfg = locked.read(REC/"E059/predictions.json")
    need(cfg["settings"] == locked.read(run/"settings.json") and
         tuple(cfg["settings"]["tops"]) == locked.TOPS, "settings")
    rows = {(r["site"], r["method"]):r for r in locked.rows(old/"light30.csv")
            if r["scope"] == "strong" and r["lag"] == "4"}
    need(len(rows) == 6, "R306")
    return SimpleNamespace(lib=locked, gate=light30.photo_gate, labels=terrain278.masks, cfg=cfg, rows=rows,
                           ref=locked.read(REC/"E042/scores.json"),
                           inputs=locked.read(REC/"E044/predictions.json")["views"])


def triples(q, ok, k, y, x, dy):
    """Same band only. Never wrap around a row, column or strip."""
    row = y+dy
    valid = (x >= 4) & (x+4 < q.shape[2]) & (row >= 0) & (row < q.shape[1])
    m = np.flatnonzero(valid)
    for h in (-4, 0, 4):
        valid[m] &= ok[k[m], row[m], x[m]+h]
    m = np.flatnonzero(valid)
    a, b, d = [q[k[m], row[m], x[m]+h] for h in (-4, 0, 4)]
    c = np.full(len(x), np.nan)
    c[m] = ((a-2*b)+d)*1000.
    same((d-b)*1000., (d-a)*500.+.5*c[m], "signed difference")
    return c


def station(lock, run, polar, site):
    lib = lock.lib
    meta = lock.cfg["stations"][site]
    fb = meta["fb"]
    need(meta == lib.read(run/(site+".json")) and fb > 0, site)
    with lib.checked(polar/"eval"/(site+".npz"), lock.ref[site]["reference_sha256"]) as f:
        ok, q, dt = [lib.cut(f[key]) for key in ("q", "depth_m", "disparity_px")]
    need(ok.dtype == bool and q.dtype == dt.dtype == np.float64 and np.isfinite(q[ok]).all(), "Q")
    same(q[ok]*dt[ok], fb, "Q stereo")
    fields = {name:np.empty(lib.SHAPE) for name in ("d0", "d1", "p0", "p1")}
    for j, top in enumerate(lib.TOPS):
        name = f"{site}_{top}.npz"
        with lib.checked(run/name, meta["files"][name]) as f:
            for key in fields:
                a = f[key]
                need(a.shape == (64, 1936) and a.dtype == np.float64, key)
                fields[key][j] = a[:, 400:1904]
    mask = ok & lib.cut(lock.labels(site)["lower"])
    d0, d1, p0, p1 = fields.values()
    original = []
    for lamp, d, p in (("30", d0, p0), ("270", d1, p1)):
        key = site+"_"+lamp
        with lib.checked(polar/"run/predictions"/(key+".npz"), lock.inputs[key]["sgbm_sha256"]) as f:
            need(np.array_equal(lib.cut(f["disparity_px"]), d, equal_nan=True), key)
            z = lib.cut(f["depth_m"]).astype(float)
        active = np.isfinite(d)
        need(np.array_equal(active, np.isfinite(z)) and np.array_equal(active, np.isfinite(p)) and
             np.all(abs(p[active]-d[active]) <= .8000001) and (p[active] > 0).all(), "finite")
        mask &= active & (abs(z-q) <= 1.) & (abs(d-dt) <= 1.)
        original.append(z)
    both = lock.gate(polar, lock, site, mask)
    k, y, x = np.nonzero(both[:, :, :-4] & both[:, :, 4:])
    need(len(x) == OLD_N[site], site+" x4")
    # Same tie convention as E059. Read the exact stored axial depth on equal disparity.
    def err(d, h):
        a = (k, y, x+h)
        z = np.where(d[a] == d1[a], original[1][a],
                     np.where(d[a] == d0[a], original[0][a], fb/d[a]))
        return z-q[a]
    data = {}
    for arm, pair in (("raw", (d0, d1)), ("pc", (p0, p1))):
        a, b = [(err(d, 4)-err(d, 0))*1000. for d in pair]
        ref = lock.rows[site, arm]
        need(int(ref["n"]) == len(x) and int(ref["centres"]) == both.sum(), site)
        for key, val in [("mse30", a*a), ("mse270", b*b), ("D", .5*(a-b)**2), ("K", a*b)]:
            same(val.mean(), float(ref[key]), (site, arm, key))
        data[arm] = np.column_stack([a, b])
    c, prev, after = [triples(q, ok, k, y, x, t) for t in (0, -8, 8)]
    data.update(c=c, proxy=(abs(prev)+abs(after))*.5, outside=x < 4)
    need(np.array_equal(np.isfinite(c), (x >= 4) & ok[k, y, np.maximum(x-4, 0)]), "third")
    return data

def select(score, take, cuts):
    z = np.asarray(score[take])
    need(np.isfinite(z).all(), "nonfinite bin")
    if cuts is None:
        cuts = np.quantile(z, (.25, .5, .75), method="linear")
    group = np.zeros(len(take), dtype=int)
    group[take] = 1+np.searchsorted(cuts, z, side="left")
    return group, cuts


def masks(d):
    third = np.isfinite(d["c"])
    core = third & np.isfinite(d["proxy"])
    return {"all":np.ones(len(third), bool), "third":third, "missing":~third, "outside":d["outside"],
            "noQ":~third & ~d["outside"], "common":core, "removed":third & ~core}


def record(site, scope, split, group, d, take, cuts=()):
    rec = dict(site=site, scope=scope, split=split, group=str(group), n=int(take.sum()))
    if len(cuts):
        rec.update(zip(("q25", "q50", "q75"), cuts, strict=True))
    if not take.any():
        return rec
    raw, pc, c = [d[key][take] for key in ("raw", "pc", "c")]
    u = pc-raw
    for name, pair in (("raw", raw), ("pc", pc), ("u", u)):
        a, b = pair.T
        for lamp, vals in (("30", a), ("270", b)):
            rec[name+"_mae"+lamp] = abs(vals).mean()
            rec[name+"_mse"+lamp] = (vals*vals).mean()
        rec[name+"_K"] = (a*b).mean()
        rec[name+"_D"] = .5*((a-b)**2).mean()
    # The bilinear terms in the change of lamp difference and product.
    rec["cross_D"] = ((raw[:, 0]-raw[:, 1])*(u[:, 0]-u[:, 1])).mean()
    rec["cross_K"] = (raw[:, 0]*u[:, 1]+raw[:, 1]*u[:, 0]).mean()
    rec["u_sum2"] = (u.sum(axis=1)**2).mean()
    if np.isfinite(c).all():
        rec["abs_c"] = abs(c).mean()
        rec["coupling"] = -(c*u.mean(axis=1)).mean()
        # Replace Q forward difference by its central secant in the identity only.
        a, b = (raw+c[:, None]/2).T
        p, q = (pc+c[:, None]/2).T
        rec["rest_T"] = .5*((p*p+q*q)-(a*a+b*b)).mean()
        rec["rest_K"] = (p*q-a*b).mean()
    if scope in ("local", "proxy") or group == "common":
        rec["abs_proxy"] = d["proxy"][take].mean()
    return rec


def measure(data):
    flags = {s:masks(d) for s, d in data.items()}
    for s, d in data.items():
        for g, take in flags[s].items():
            yield record(s, "base", "-", g, d, take)
    for scope in ("main", "local", "proxy"):
        using = "third" if scope == "main" else "common"
        scores = {s:abs(d["proxy" if scope == "proxy" else "c"]) for s, d in data.items()}
        z = np.concatenate([v[flags[s][using]] for s, v in scores.items()])
        need(len(z) and np.isfinite(z).all(), "support")
        pooled = np.quantile(z, (.25, .5, .75), method="linear")
        for split in ("pooled", "station"):
            for s, d in data.items():
                take = flags[s][using]
                need(take.any(), (s, using))
                group, q = select(scores[s], take, pooled if split == "pooled" else None)
                need(np.array_equal(group > 0, take), (s, scope))
                for g in range(1, 5):
                    yield record(s, scope, split, g, d, group == g, q)


def output(rows, write):
    f = io.StringIO()
    names = list(dict.fromkeys(key for r in rows for key in r))
    w = csv.DictWriter(f, names, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(v, ".17g") if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    csv_bytes = f.getvalue().encode()
    path = HERE/"moments.csv"
    if write and not path.exists():
        with path.open("xb") as file:
            file.write(csv_bytes)
    need(path.read_bytes().replace(b"\r\n", b"\n") == csv_bytes, "moments differ")
    print(len(rows), sha256(csv_bytes).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("r306", "e059_run", "polar"):
        p.add_argument(name, type=Path)
    p.add_argument("--write", action="store_true", help="create missing table only")
    args = p.parse_args()
    old, run, polar = [v.resolve() for v in (args.r306, args.e059_run, args.polar)]
    lock = setup(old, run)
    data = {}
    for s in "ABC":
        data[s] = station(lock, run, polar, s)
        print(s, {group:int(take.sum()) for group, take in masks(data[s]).items()}, flush=True)
    output(list(measure(data)), args.write)


if __name__ == "__main__":
    main()
