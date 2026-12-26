"""Short cross-process replay. Choose coordinates before reading the result table."""
import csv
from pathlib import Path
import time
import torch

from study import one, verify, check
from synthetic import SEEDS, ANGLES, CASES
from summary import read


def sample():
    # 16 cases covering both seeds, all angles and all six regimes.
    schedule = ("low", "rich", "tilt", "fold", "diagonal", "alias", "rich", "low")
    alternate = ("alias", "tilt", "fold", "rich", "low", "diagonal", "low", "fold")
    return [(seed, a, c) for seed, cases in zip(SEEDS["holdout"], (schedule, alternate))
            for a, c in zip(ANGLES, cases)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    selected = sample()
    check(len(selected) == 16 and {k[2] for k in selected} == set(CASES), "schedule")
    verify()
    read("holdout")
    with Path(__file__).with_name("holdout.csv").open(encoding="utf8") as source:
        saved = {(int(r["seed"]), r["angle"], r["case"], r["method"]): r
                 for r in csv.DictReader(source)}
    t0 = time.perf_counter()
    n = 0
    for key in selected:
        for row in one(*key, repeat=False):
            expected = saved[key+(row["method"],)]
            check(expected.keys() == row.keys(), "columns")
            for field, value in row.items():
                if field not in ("seconds", "diagnostic_s"):
                    check(expected[field] == str(value), f"{key} {row['method']} {field}")
            n += 1
        print(*key, n, round(time.perf_counter()-t0, 2), flush=True)
    print("Verified", n, "records including prediction hashes.")
