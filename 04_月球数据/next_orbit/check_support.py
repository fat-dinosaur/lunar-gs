"""Reconcile the public table, give discrete common supports and altitude-wise counts."""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .support import LEVELS_M, read_windows, supported_nodes, node_runs
else:
    from support import LEVELS_M, read_windows, supported_nodes, node_runs


def report(root):
    rows = read_windows(root/"station_windows.csv")
    agg = json.loads((root/"station_summary.json").read_text(encoding="utf8"))
    if len(agg) != 17 or {str(w.orbit) for w in rows.values()} != set(agg)-{"all"}:
        raise ValueError("orbit list")
    result = {}
    for orbit, summary in agg.items():
        group = [w for w in rows.values() if orbit in ("all", str(w.orbit))]
        if len(group) != summary["total"] or sum(w.stable_64 for w in group) != summary["stable_64"]:
            raise ValueError("counts "+orbit)
        for mode in ("center", "box"):
            box = mode == "box"
            subset = [w for w in group if not box or w.interpolated == "checked"]
            nodes = [supported_nodes(w, box=box) for w in subset]
            runs = [node_runs(w, box=box) for w in subset]
            counts = Counter(z for seq in nodes for z in seq)
            measures = dict(zero=counts[0], unknown=len(group)-len(nodes),
                            any=sum(bool(v) for v in nodes), all=sum(len(v) == 89 for v in nodes),
                            nodes=sum(counts.values()))
            for field, n in measures.items():
                if n != summary[f"{mode}_{field}_64"]:
                    raise ValueError(f"mismatch {orbit} {mode} {field}")
            if orbit == "all":
                result[mode] = dict(**measures,
                                    run_counts=dict(Counter(len(v) for v in runs)),
                                    common_nodes_m=[z for z in LEVELS_M if counts[z] == len(group)],
                                    counts_at_250m_from_minus_11000=[counts[z] for z in LEVELS_M])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", action="store_true", help="validate the just-generated local files")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    print(json.dumps(report(here.parents[1]/"local/next_orbit" if args.generated else here), indent=1))
