"""Deterministic arithmetic counterexamples. Synthetic labels and positive heights only."""
import argparse
import csv
import io
from pathlib import Path

from score import Reading, compare, horizontal


SETTINGS = dict(cap_m=10., penalty_m=5., k_per_pass=1)


def synthetic(rows):
    """Each row supplies pass, stratum, two residuals (None means failed), and reference flag."""
    plan, ref, base, cand = {}, {}, {}, {}
    for i, (p, label, b, c, known) in enumerate(rows, 1):
        key = (p, i)
        plan[key] = label
        ref[key] = Reading(100) if known else Reading(None, "no_reference")
        base[key] = Reading(100+b) if b is not None else Reading(None, "unsupported")
        cand[key] = Reading(100+c) if c is not None else Reading(None, "unsupported")
    return plan, ref, base, cand


def cases():
    yield "shadow", [("A", "lit", 2, 1, True)]*6 + [("A", "dark", 2, None, True)]*4
    yield "lost_pass", [(p, "unknown", 2, None if p == "B" else 1, True) for p in "ABC"]
    yield "weights", [(p, "lit", 2, err, True) for p, n, err in
                      (("A", 53, 1), ("B", 48, 4.1), ("C", 53, 1)) for _ in range(n)]
    yield "no_ref", [("A", "unknown", 2, 2.4, False)]
    yield "gross", [("A", "lit", 6, 0, True)] + [("A", "lit", 1, 2, True)]*2
    yield "tail", [("A", "lit", 2, 1, True)]*9 + [("A", "dark", 2, 100, True)]
    yield "both_fail", [("A", "dark", None, None, True)]


def displacement():
    p, ref, b, c = synthetic([("A", "lit", 4, 1, True), ("B", "lit", 1, 4, True),
                              ("C", "dark", 2, 2, True)])
    # Two synthetic rereads. Hold reference fixed and set k=0 to isolate displacement.
    return horizontal(p, ref, {"west": (b, c), "east": (c, b)}, cap_m=10, penalty_m=5)


def render():
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("synthetic_case", "passes", "n", "base_coverage", "cand_coverage",
                     "joint_with_ref_n", "raw_common_gain_m", "strict_common_gain_m",
                     "latent_lo_m", "latent_hi_m", "service_lo_m", "service_hi_m",
                     "service_pooled_lo_m", "service_pooled_hi_m",
                     "service_k1_lo_m", "service_k1_hi_m"))

    def fmt(x):
        if x is None:
            return "NA"
        return "0.000000" if abs(x) < 5.e-7 else f"{x:.6f}"

    for label, rows in cases():
        result = compare(*synthetic(rows), **SETTINGS)
        q = result["equal_pass"]
        writer.writerow((label, len(result["by_pass"]), q["n"], fmt(q["coverage"]["base"]),
                         fmt(q["coverage"]["candidate"]), q["joint"]["with_ref"]["both"]["n"],
                         fmt(q["raw"]["common_gain_m"]), fmt(q["strict_common_gain_m"]),
                         *map(fmt, q["latent"]["gain_m"]), *map(fmt, q["service"]["gain_m"]),
                         *map(fmt, result["pooled"]["service"]["gain_m"]),
                         *map(fmt, q["contaminated_gain_m"]["service"])))
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("examples.csv")
    table = render()
    if args.write:
        path.write_bytes(table.encode("utf-8"))
    elif args.check:
        if path.read_bytes() != table.encode("utf-8"):
            raise SystemExit("Synthetic table mismatch")
        print("Verified synthetic table")
    else:
        print(table, end="")
    h = displacement()
    print("Synthetic global and per-pass shift bounds (m, k=0):",
          h["global_gain_m"], h["per_pass_gain_m"])
