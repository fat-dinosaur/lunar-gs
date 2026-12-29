"""CLI for the R315 post-hoc calculations. Never fits or modifies a prediction."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import run_budget
from ceiling import report
from source import read, write_table
from tables import collapse


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e59", type=Path, required=True, help="E059 run directory")
    ap.add_argument("--polar", type=Path, required=True, help="T11 root with eval/ and run/")
    ap.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        raise ValueError("out must be empty")
    stats, costs = defaultdict(Counter), defaultdict(Counter)
    buffers, examples, tables = [], {}, defaultdict(list)
    for domain, site, arrays in read(args.e59, args.polar, tables):
        report(arrays, domain, site, stats, costs, buffers, examples)
    tables["examples"] = list(examples.values())
    summary = collapse(tables, stats, costs)
    run_budget(buffers, summary, tables)
    print("TT / common originals", summary["TT", "D"])
    for name, rows in tables.items():
        write_table(args.out, name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
