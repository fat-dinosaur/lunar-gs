"""Exercise both CLIs only on public artificial development 1. Never accepts other data."""
from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import seals as s
from nominal import HERE, SHARED

DEV = SHARED/"local/worktrees/stereo_validation/local/lunokhod_sim/dev/1"
LOG = HERE/"development_demo.json"


def call(name, *args):
    start = perf_counter()
    run = subprocess.run([sys.executable, "-B", str(HERE/(name+".py")), "dev", *args],
                         stdout=subprocess.PIPE, check=True)
    return run.stdout.decode("ascii"), round(perf_counter()-start, 3)


def run(folder):
    pack, pin, out = folder/"package", folder/"dev.sha256", folder/"report"
    text, prediction = call("predict", "--images", DEV, "--out", pack)
    digest = text.splitlines()[-1]
    s.require(digest == s.sha((pack/"prediction.json").read_bytes()), "bad CLI digest")
    s.write_new(pin, (digest+"\n").encode("ascii"))
    verified = s.verify(pack, "dev", pin)[1]
    previous = json.loads((HERE.parent/"double_right/development_prediction.json").read_bytes())
    record, arrays, _ = verified[0]
    s.require(record["arrays"] == previous["arrays"] and record["result"] == previous["result"],
              "does not reproduce existing sealed development prediction")
    text, scoring = call("score", "--package", pack, "--commitment", pin, "--truth", DEV,
                         "--out", out)
    summary = json.loads(text)
    s.require(summary == json.loads((out/"summary.json").read_bytes()) and
              summary["prediction_sha256"] == digest and summary["proceed"] is None,
              "invalid development role")
    tables = {}
    for name, expected in summary["tables_sha256"].items():
        s.require(s.sha((out/name).read_bytes()) == expected, "table mismatch")
        with (out/name).open(encoding="utf-8", newline="") as f:
            tables[name] = list(csv.DictReader(f))
    loc, = tables["locations.csv"]
    records = tables["methods.csv"]
    s.require(len(records) == 12 and len(arrays) == 32, "unexpected development outputs")
    common = {row["method"]: {k: float(row[k]) for k in ("mae_m", "center_error_m",
                                                          "edge_mae_weighted_m")}
              for row in records if row["domain"] == "common"}
    return dict(summary=summary, location=loc, common=common,
                prediction_s=prediction, scoring_s=scoring)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        data = run(Path(temp))
    if args.record:
        s.write_new(LOG, s.encode(data))
    else:
        previous = json.loads(LOG.read_bytes())
        s.require(all(data[k] == previous[k] for k in ("summary", "location", "common")),
                  "development replay mismatch")
    print(s.encode(data).decode(), end="")
