"""All scheduled sites and models. Never pass any target measurement to a source model."""
import argparse
from pathlib import Path
from time import perf_counter

from gb_score import HERE, LOCK, ORDER, PLAN, canonical, correlation, open_scoring
from score_source import table, single_cpu


def evaluate(local, shared):
    start = perf_counter()
    results, textures = [], {}
    with open_scoring(local, shared=shared) as s, single_cpu() as pools:
        print("locked", LOCK, "pools", pools, flush=True)
        for key in ORDER:
            for model in PLAN["models"]:
                if key not in s.sources:
                    row = dict(site=key, status=s.lock[key]["source_status"])
                else:
                    z = s.sources[key][model]
                    if canonical(z) != s.lock[key]["sha256"][model]:
                        raise ValueError("changed prediction")
                    row, samples = s.score(key, z, return_observations=True)
                    if samples is not None and 2 in samples["iof"] and 3 in samples["iof"]:
                        textures[key, model] = samples["iof"][2], samples["iof"][3]
                results.append(dict(model=model, **row))
            print(key, results[-1]["status"], round(perf_counter()-start, 2), flush=True)
    for row in results:
        key, model = row["site"], row["model"]
        nxt = ORDER[(ORDER.index(key)+1) % len(ORDER)]
        row.update(other_site=nxt, permuted=None)
        if (key, model) in textures and (nxt, model) in textures:
            row["permuted"] = correlation(textures[key, model][0], textures[nxt, model][1])
    return table(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, default=Path("local"))
    p.add_argument("--shared", type=Path, default=Path("."))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    out = evaluate(args.local, args.shared).encode()
    path = HERE/"scores.csv"
    if args.write:
        path.write_bytes(out)
    elif path.read_bytes() != out:
        raise ValueError("different scores")
