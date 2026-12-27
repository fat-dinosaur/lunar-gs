"""No kernels needed. Re-solve all graphs and export optional window-independent designs."""
from pathlib import Path
import csv
import io
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from support_split.layout import BASE, WIDTHS, grids, points, require
from support_split.optimize import constrained, dihedral, optimum, quadrant_masks, union

LAYERS = (("original", "grid"), ("original", "outer"), ("uniform", "outer"),
          ("bands", "grid"), ("bands", "outer"))


def graph(lines):
    return tuple(union(int(s, 16) for s in r) for r in zip(*lines, strict=True))


def solve(rows, xy, square):
    q = quadrant_masks(xy)
    out = {"maximum": optimum(rows), "sweep": constrained(rows, q[:49], q[49:])}
    if square:
        out["d4"] = dihedral(rows)
    return out


def metric(xy, old):
    def stats(z):
        d = np.linalg.norm(z[:, None] - z[None, :], axis=2)
        np.fill_diagonal(d, np.inf)
        return [round(float(v), 6) for v in
                (d.min(), *np.ptp(z, axis=0), np.diff(np.unique(z[:, 1])).max())]
    return {"seven": stats(xy[:49]), "six": stats(xy[49:]), "all": stats(xy),
            "max_move_m": round(float(abs(xy - old).max()), 6)}


def count(s):
    return sum(i.bit_count() for i in s)


def row_summary(tag, row, n):
    o = row["solution"]
    both = o["sweep"].get("quadrants") or {}
    d4 = o.get("d4") or {}
    out = dict(zip(("k", "width", "layout", "layer"), tag))
    out.update(labels=n, edges=row["edges"], same=row.get("same", ""), U=o["maximum"]["total"],
               complete=int(o["sweep"]["complete"]))
    for key, c in (("four", both.get("count")), ("fair", both.get("fair")), ("d4", d4.get("count"))):
        for col, value in zip(("total", "7", "6"), [c["total"], *c["n"]] if c else [""]*3):
            out[key + "_" + col] = value
    for j in (0, 1):
        out["track" + str(j+1)] = row["per_track"][j]
        for i, name in enumerate(("7", "6")):
            out[f"intra{j+1}_{name}"] = row["within"][j][i]
    return out


def run():
    docs = []
    table = []
    cache = {}
    common = {w: [] for w in WIDTHS}
    ticks, _ = grids()
    inputs = [json.loads(s) for s in (HERE/"graphs.jsonl").read_text(encoding="ascii").splitlines()]
    require([(e["k"], e["width"]) for e in inputs] ==
            [(k, w) for k in ticks for w in WIDTHS], "denominator")
    for entry in inputs:
        k, width = entry["k"], entry["width"]
        require(entry["nh"] == len(ticks[k]) and entry["end"] == [ticks[k][0], ticks[k][-1]], "domain")
        old = points(k, width)
        for name, layer in LAYERS:
            xy = points(k, width, name, sum(entry["slopes"])/2)
            t = [r[layer] for r in entry[name]]
            rows = graph([v["edges"] for v in t])
            square = name == "original"
            if square and layer == "grid":
                common[width].append([format(a, "x") for a in rows])
            centered = xy - [0., 256*k]
            key = (rows, square, tuple(quadrant_masks(centered)))
            if key not in cache:
                cache[key] = solve(rows, centered, square)
            tag = (k, width, name, layer)
            row = dict(tag=tag, edges=count(rows), solution=cache[key],
                       per_track=[sum(int(a, 16).bit_count() for a in v["edges"]) for v in t],
                       within=[v["within"] for v in t], metrics=metric(xy, old))
            if layer == "grid":
                row["same"] = count(graph([v["same"] for v in t]))
            docs.append(row)
            table.append(row_summary(tag, row, entry["nh"]))
    for width in WIDTHS:
        # Shared layout across k, still only asserting non-reuse within each k.
        rows = graph(common[width])
        docs.append(dict(tag=("shared", width, "original", "grid"), edges=count(rows),
                         solution=solve(rows, BASE, True)))
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return {"certificates.jsonl": "".join(json.dumps(r, separators=(",", ":"),
                                                     allow_nan=False) + "\n" for r in docs),
            "summary.csv": f.getvalue()}


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--record"]), "report.py [--record]")
    for name, body in run().items():
        path = HERE/name
        if "--record" in sys.argv:
            with path.open("x", encoding="ascii", newline="\n") as dst:
                dst.write(body)
        else:
            require(path.read_text(encoding="ascii") == body, name)
        print(name, len(body.splitlines()), len(body))
