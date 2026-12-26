"""R091. Only the two fixed Git trees of published predictions and two aggregate tables."""
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

for name in ("OPENBLAS", "OMP", "BLIS", "NUMEXPR", "MKL"):
    os.environ[name+"_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REV = "9c710b4cce0586a1334f85a05744e4381e9a524d"
BASE = "06_实验与结果/"
CONFIG = {
    "E014": (436, 4202, 16, "ed410fd90fe4da8dc5acb5895d6910bd8d79756a",
             "records/E014/strata.csv", "5adf2dc5ec842327c41f1086c3a4581bb104c6d7bdbea502e04abe3552dcc6b5"),
    "E022": (364, 5648, 13, "26e472e59555e31acfdc937db468925b098e9b5b",
             "replication/E022/settlement/strata.csv", "4c2c8e87f20683be349a25c8e83f4ddcead5fb0e5436094b4f51a16268ce0a98")}
METHODS = "plane stereo prior gs inverse joint traditional p_direct p_gs p_inverse".split()
MODES = ("disc", "point")
CAPS = (1, 5, 20)
T = METHODS.index("traditional")
ALT = [METHODS.index(m) for m in "gs prior stereo p_gs inverse joint p_direct p_inverse plane".split()]
IMPLEMENTATION = "bd72e72e49349d00825569e914b76b26d5f60bfd750eadaffdaf2c199de2869d"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def encode(d):
    return (json.dumps(d, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def blobs(site):
    n, _, _, tree, table, pin = CONFIG[site]
    path = BASE+"replication/"+site+"/sealed/"
    cmd = ["git", "--no-lazy-fetch", "--no-replace-objects"]
    check(subprocess.check_output(cmd+["rev-parse", REV+":"+path[:-1]], cwd=ROOT).decode().strip() == tree,
          "wrong public prediction tree")
    names = [BASE+table, path+"prediction.json"]+[path+f"{i:03}.json" for i in range(1, n+1)]
    with subprocess.Popen(cmd+["cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for i, name in enumerate(names):
                proc.stdin.write((REV+":"+name+"\n").encode())
                proc.stdin.flush()
                _, kind, size = proc.stdout.readline().decode().split()
                check(kind == "blob" and 0 < int(size) < 2_000_000, "object")
                data = proc.stdout.read(int(size))
                check(len(data) == int(size) and proc.stdout.read(1) == b"\n", "short object")
                check(i or sha(data) == pin, "aggregate pin")
                yield data
        finally:
            proc.stdin.close()
        check(proc.wait() == 0, "git")


def aggregates(data, n):
    # No signed errors, individual labels, or other study outputs.
    use = {}
    rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
    check(len(rows) == 104*n, "strata size")
    for r in rows:
        if (r["kind"], r["mask"]) != ("same", "common"):
            continue
        key = (int(r["orbit"]), r["readout"], r["method"])
        check(key not in use and key[1] in MODES and key[2] in METHODS, "stratum identity")
        cols = "original predicted available original_mass prediction_mass available_mass coverage mae_m rmse_m".split()
        cols += [f"{c}{k}" for c in ("observed", "service") for k in CAPS]
        use[key] = {k: float(r[k]) for k in cols}
    check(len(use) == 20*n, "same common table")
    return use


def moment_check(row, n, count, predicted, mass):
    p = mass*n
    check(row["original"] == count and row["predicted"] == row["available"] == predicted > 0, "counts")
    check(max(abs(row["original_mass"]-1/n), abs(row["prediction_mass"]-mass),
              abs(row["available_mass"]-mass), abs(row["coverage"]-p)) <= 1e-9, "support weight")
    check(0 <= row["mae_m"] <= row["rmse_m"]+1e-9, "moments")
    for cap in CAPS:
        obs = row["observed"+str(cap)]
        check(0 <= obs <= p*min(cap, row["mae_m"])+1e-9 and
              abs(row["service"+str(cap)]-obs-(1-p)*cap) <= 1e-9, "cost accounting")


def data_for(site):
    n, edge_count, nt, tree, _, pin = CONFIG[site]
    stream = blobs(site)
    table = aggregates(next(stream), nt)
    first = next(stream)
    manifest = json.loads(first)
    job = manifest["job"]
    check(sha(encode(job)) == manifest["job_sha256"] and manifest["schema"] == site+".image-only.1" and
          job["prediction"]["05_算法代码/paired_innovation/__init__.py"] == IMPLEMENTATION, "job")
    lengths, es, den, win, track = [], [], [], [], []
    pred = {kind: [] for kind in MODES}
    seen, stations, pairs = set(), set(), []
    for index, (info, raw) in enumerate(zip(manifest["records"], stream, strict=True), 1):
        check(info["receipt_sha256"] == sha(raw), "receipt")
        item = json.loads(raw)
        b = item["binding"]
        pos = b["position"]
        check(info["key"] == pos["key"] == f"{index:03}" and info["site"] == pos["site"]
              and info["site"] not in stations and b["job_sha256"] == manifest["job_sha256"]
              and b["methods"] == METHODS and b["height_unit"] == "m" and b["diameter_m"] == 5
              and b["kernel"] == "P1-uniform-disc" and b["step_m"] == 1.5
              and item["signature"] == sha(encode(b)), "binding")
        stations.add(info["site"])
        points = {v["key"]: v for v in item["spots"]}
        check(list(points) == pos["point_keys"] and len(item["same_edges"]) == pos["same_edges"], "spots")
        for edge in item["same_edges"]:
            a, z = edge["key_a"], edge["key_b"]
            check((a, z) not in seen and a.rsplit("/", 1)[0] == z.rsplit("/", 1)[0] and a < z
                  and int(a.split("/")[0]) == pos["orbit"], "same-frame edge")
            seen.add((a, z))
            pairs.append((a, z))
            u, v = points[a], points[z]
            vector = np.subtract(v["es_m"], u["es_m"])
            check(abs(np.linalg.norm(vector)-edge["baseline_m"]) < 1.e-7, "local axes")
            es.append(vector)
            lengths.append(edge["baseline_m"])
            den.append(edge["inv_weight"])
            win.append(index)
            track.append(pos["orbit"])
            for kind in MODES:
                values = []
                for endpoint in (u["common"], v["common"]):
                    full, arr = endpoint[kind+"_full"], endpoint[kind+"_m"]
                    check(type(full) is bool and len(arr) == len(METHODS) and
                          (np.isfinite(arr).all() if full else all(x is None for x in arr)), "readout")
                    if full:
                        values.append(arr)
                # Keep only co-supported prediction differences in memory.
                pred[kind].append(np.subtract(values[1], values[0]) if len(values) == 2 else [np.nan]*10)
    tr = np.asarray(track)
    tracks = np.unique(tr)
    check(len(stations) == n and len(seen) == edge_count and len(tracks) == nt
          and all(type(k) is int and k > 0 for k in den), "inventory")
    w = 1./np.asarray(den)
    info = dict(tree=tree, windows=n, original_edges=edge_count, tracks=nt,
                prediction_sha256=sha(first), strata_sha256=pin)
    modes = {}
    for kind in MODES:
        values = np.asarray(pred[kind])
        ok = np.isfinite(values[:, T])
        support = np.where(ok, w, 0.)
        totals = {k: [] for k in ("mse", "mae", "cap1", "cap5", "cap20")}
        for orbit in tracks:
            idx = np.flatnonzero(tr == orbit)
            count = int(ok[idx].sum())
            check(sum(Fraction(1, den[i]) for i in idx) == Fraction(1, nt), "original mass")
            mass = float(sum(Fraction(1, den[i]) for i in idx if ok[i]))
            rows = [table[int(orbit), kind, method] for method in METHODS]
            for r in rows:
                moment_check(r, nt, len(idx), count, mass)
            totals["mse"].append([mass*r["rmse_m"]**2 for r in rows])
            totals["mae"].append([mass*r["mae_m"] for r in rows])
            for c in CAPS:
                totals["cap"+str(c)].append([r["observed"+str(c)]/nt for r in rows])
        modes[kind] = NS(ok=ok, v=values, weight=support, p=float(support.sum()),
                         sums={k: np.array(t) for k, t in totals.items()})
    check(not (modes["disc"].ok & ~modes["point"].ok).any(), "disc outside point domain")
    return NS(site=site, w=w, es=np.array(es), length=np.array(lengths), win=np.array(win), pairs=pairs,
              tr=tr, tracks=tracks, modes=modes, info=info)
