"""R158 developer-only audit. Use --check to replay without writing any files."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
from collections import defaultdict
from dataclasses import asdict
from time import perf_counter
from hashlib import sha256
import argparse
import csv
import math
import sys
from fixtures import HERE, np, scenes, strip, blind, discrete_proof
from illumination_rank import predict

SCORES = ("H", "S", "depth_m", "kappa", "gamma3", "eta")


def predict_all():
    out, elapsed = [], []
    for g in range(8):
        for im, geom, info in scenes(g):
            start = perf_counter()
            p = predict(im, **geom)
            elapsed.append(perf_counter()-start)
            h = sha256(np.asarray(im, dtype="<f8").tobytes()).hexdigest()
            out.append(dict(case=len(out), **info, image_sha=h, **asdict(p)))
    print("mean, p95 solve ms", np.mean(elapsed)*1000, np.percentile(elapsed, 95)*1000)
    assert len(out) == 1536
    return out


def summarize(rows):
    buckets = defaultdict(list)
    for r in rows:
        d = r["actual_m"]
        assert all(np.isfinite(r[k]) and r[k] >= 0. for k in SCORES)
        r["hit"] = int(d/2 <= r["depth_m"] <= 1.5*d) if d else None
        r["action_hit"] = int(d/2 <= r["action_m"] <= 1.5*d) if d else None
        r["error_m"] = abs(r["depth_m"]-d)
        r["action_error_m"] = abs(r["action_m"]-d)
        key = r["sd"], r["offset_m"], r["world"]
        for a, b in (("all", "all"), ("law", r["law"]), ("rotated", r["rotated"])):
            buckets[*key, a, b].append(r)
    for (sd, offset, world, layer, field), sub in buckets.items():
        def add(k):
            return None if sub[0][k] is None else sum(r[k] for r in sub)
        means = {k+"_mean": np.mean([r[k] for r in sub]) for k in SCORES+("error_m", "action_error_m")}
        worst = max(sub, key=lambda r: r["error_m"])
        yield dict(sd=sd, offset_m=offset, world=world, layer=layer, field=field, n=len(sub),
                   hit=add("hit"), action_hit=add("action_hit"), **means, worst_case=worst["case"],
                   worst_m=worst["error_m"], max_H=max(r["H"] for r in sub), max_S=max(r["S"] for r in sub))


def rank(rows):
    for sd in (.002, 0.):
        for offset in (0., .5):
            for group in range(8):
                sub = [r for r in rows if r["group"] == group and r["sd"] == sd and
                       r["offset_m"] == offset and r["world"] in ("D10", "D20")]
                pos, neg = ([r for r in sub if r["hit"] == ok] for ok in (1, 0))
                assert len(sub) == 16
                stats = {}
                for k in SCORES:
                    diff = [p[k]-n[k] for p in pos for n in neg]
                    stats[k] = np.mean([1. if x > 0. else .5 if x == 0. else 0. for x in diff]) if diff else None
                yield dict(sd=sd, offset_m=offset, group=group, hits=len(pos), misses=len(neg), **stats)


def counts(rows, summary, ranks):
    print("distinct image pairs", len({r["image_sha"] for r in rows}))
    for sd in (.002, 0.):
        for offset in (0., .5):
            r = [x for x in ranks if x["sd"] == sd and x["offset_m"] == offset]
            s = [x for x in r if x["H"] is not None]
            print("noise, offset, hits, comparable groups", sd, offset, sum(x["hits"] for x in r), len(s),
                  {k: round(np.mean([x[k] for x in s]), 6) for k in SCORES} if s else {})
    for r in summary:
        if r["sd"] and not r["offset_m"] and r["layer"] in ("all", "rotated"):
            print(r["world"], r["field"], r["hit"], r["action_hit"], *(round(r[k], 6) for k in
                  ("error_m_mean", "H_mean", "S_mean", "worst_m")), r["worst_case"])


def table(name, rows, write):
    path = HERE/(name+".csv")
    if write:
        with path.open("x", newline="", encoding="ascii") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open(encoding="ascii", newline="") as f:
            for i, (p, q) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                assert list(p) == list(q)
                for key, item in q.items():
                    if isinstance(item, (float, np.floating)):
                        assert math.isclose(float(p[key]), item, abs_tol=1.e-9, rel_tol=1.e-8), (i, key, p[key], item)
                    else:
                        assert p[key] == ("" if item is None else str(item)), (i, key)
    print(name, len(rows), "written" if write else "matched")


def main(write):
    start = perf_counter()
    print("discrete checks", discrete_proof())
    rows = predict_all()
    summary = list(summarize(rows))
    ranks = list(rank(rows))
    counts(rows, summary, ranks)
    for name, data in (("moments", [strip(False), strip(True)]), ("blind", list(blind())),
                       ("cases", rows), ("summary", summary), ("order", ranks)):
        table(name, data, write)
    print("elapsed seconds", perf_counter()-start)
    if sys.platform == "win32":
        import ctypes as ct
        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("more", ct.c_size_t*7)]
        mem = Memory()
        mem.size = ct.sizeof(mem)
        assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(mem), mem.size)
        assert 0 < mem.peak < 1_000_000_000
        print("peak working set MiB", mem.peak/2**20)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("require assertions")
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--record", action="store_true")
    options.add_argument("--check", action="store_true")
    main(parser.parse_args().record)
