"""Synthetic readings only. Read public key/weight columns, never a seal."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jackson_channel import channel_summary
from jackson_channel.inputs import METHODS

SEED = 140519


def public(stem):
    path = Path(__file__).resolve().parents[2]/"04_月球数据"/"next_region"/(stem+".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def manufactured(kind):
    if kind not in {"missing", "mixed", "dense", "coherent"}:
        raise ValueError(kind)
    rng = Random(SEED)
    rows, refs = {}, {}
    for index, r in enumerate(public("centers"), 1):
        site = r["window"]
        pos = dict(site=site, key=f"{index:03d}", orbit=int(r["orbit"]), frames=int(r["frames"]),
                   point_keys=[], same_edges=int(r["same"]))
        bind = dict(position=pos, methods=list(METHODS), diameter_m=5., height_unit="m")
        rows[site] = dict(binding=bind, result=dict(status="ok"), spots=[], same_edges=[])

    def disc(values, full):
        return dict(disc_full=full, disc_m=values if full else [None]*len(values))

    origins = {}
    for r in public("spots"):
        key = r["local_id"]
        site = r["window"]
        row = rows[site]
        _, record, spot = map(int, key.split("/"))
        row["binding"]["position"]["point_keys"].append(key)
        y = rng.randint(-18000, 18000)
        refs[key] = (None if kind == "missing" or kind == "mixed" and rng.random() < .18
                     else y-origins.setdefault(site, y))
        support = kind != "mixed" or rng.random() > .20
        ten = support and (kind != "mixed" or rng.random() > .15)
        if kind == "coherent":
            z = [(spot-3)*(k-3.)/14+y/1000 for k in range(10)]
        else:
            offset = rng.gauss(0., .45)
            if kind == "mixed" and rng.random() < .12:
                offset += rng.choice([-5., 5.])
            z = [y/1000+offset+rng.gauss(0., .32) for k in range(10)]
        row["spots"].append(dict(key=key, record=record, spot=spot,
                                 common6=disc(z[:6], support), common=disc(z, ten)))
    for r in public("edges"):
        if r["kind"] == "same":
            rows[r["window"]]["same_edges"].append(dict(
                key_a=r["a"], key_b=r["b"], inv_weight=int(r["weight_denominator"])))
    return list(rows.values()), refs


def measure(case):
    rows, refs = manufactured(case)
    t = perf_counter()
    summary = channel_summary(rows, refs)
    seconds = perf_counter()-t
    raw = (json.dumps(summary, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
           +"\n").encode()
    assert len(raw) < 100000
    runs = [v for c in summary["contrasts"] for v in c["channel"].values()]
    return dict(case=case, seconds=round(seconds, 4), bytes=len(raw), sha256=sha256(raw).hexdigest(),
                max_gap_m=max(max(x["gap_m"]) for x in runs),
                splits=sum(sum(x["splits"]) for x in runs),
                max_splits=max(max(x["splits"]) for x in runs),
                closed=sum(sum(x["closed"]) for x in runs),
                target=sum(sum(x["within_target"]) for x in runs),
                evaluated=[summary["domains"][d]["evaluated"] for d in ("common6", "common")],
                first=summary["contrasts"][0])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"]):
        raise SystemExit("run without arguments to verify")
    cases = []
    for name in ("missing", "mixed", "dense", "coherent"):
        result = measure(name)
        print(json.dumps({k: v for k, v in result.items() if k != "first"}, allow_nan=False), flush=True)
        result.pop("seconds")
        cases.append(result)
    text = json.dumps(dict(seed=SEED, synthetic_only=True, cases=cases), sort_keys=True,
                      indent=2, allow_nan=False)+"\n"
    path = Path(__file__).with_name("synthetic_check.json")
    if sys.argv[1:] == ["--record"]:
        with path.open("x", encoding="utf8", newline="") as f:
            f.write(text)
    if text != path.read_text(encoding="utf8"):
        raise AssertionError("different synthetic results")
