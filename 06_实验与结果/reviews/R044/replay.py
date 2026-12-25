"""Optional byte replay of all nine methods in memory. No study output directory."""
import csv
import hashlib
import io
from itertools import product
import json
import sys

from tables import SRC, HS, BASE
sys.path.insert(0, str(SRC))
from study import evaluate, fd_rows, summarize, rates, decide


def main():
    receipt = json.loads((BASE / "receipt.json").read_bytes())

    def compare(filename, rows):
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        digest = hashlib.sha256(buf.getvalue().encode("ascii")).hexdigest()
        print(filename, len(rows), digest, flush=True)
        assert digest == receipt["outputs"][filename]

    compare("fd.csv", fd_rows())
    rows = []
    for key in product(range(3), range(3), range(3), HS):
        rows.extend(evaluate(*key))
    compare("trials.csv", rows)
    summary = summarize(rows)
    compare("summary.csv", summary)
    orders = rates(summary)
    compare("rates.csv", orders)
    assert decide(orders) == receipt["criteria"]


if __name__ == "__main__":
    main()
