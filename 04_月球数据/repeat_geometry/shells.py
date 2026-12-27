"""Four real cameras × 105 synthetic targets × 89 radii per site, no scene input."""
import argparse
import csv
from functools import reduce
import io
import json
import operator

import numpy as np

from pinned import HERE, R, SOURCE, require
from runtime import pair, locate, world, coordinates

HEIGHTS = range(-11000, 11001, 250)
N = 105
ALL = (1 << N)-1


def grid(site, expanded=False):
    x, y = (1100, 3100) if expanded else (500, 2500)
    e, n = np.meshgrid(np.linspace(-x, x, 5), np.linspace(-y, y, 21))
    return np.column_stack([e.ravel(), n.ravel(), *coordinates(site, e.ravel(), n.ravel())])


def save_csv(file, rows, record):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE/file
    if record and not path.exists():
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(out.getvalue())
    require(path.read_text("ascii") == out.getvalue(), "replay differs "+file)


def probe(c, points, radius):
    """Outside-column extrapolations do not count. Missing includes solver and near-side failure."""
    mask, safe, missing, margins, errors = 0, 0, 0, [], []
    for k, p in enumerate(points):
        result = locate(c, p)
        if result is None:
            missing += 1
            continue
        u, v, margin = result
        margins.append(margin)
        if c.inside(u, v):
            mask |= 1 << k
            if margin >= 64.:
                safe |= 1 << k
            hit = c.ray(u, v).intercept(radius)
            errors.append(float(np.linalg.norm(hit-p)))
    return mask, safe, missing, min(margins, default=None), max(errors, default=None)


def summary(site, tag, h, probes):
    row = dict(site=site, grid=tag, h_m=h)
    for title, i in (("raw", 0), ("safe", 1)):
        masks = [p[i] for p in probes]
        a, b = masks[0] & masks[1], masks[2] & masks[3]
        for key, value in zip(("A", "B", "AB"), (a, b, a & b)):
            row[title+"_"+key] = value.bit_count()
        for key, value in zip(("a1", "a2", "b1", "b2"), masks):
            row[title+"_"+key+"_hex"] = f"{value:027x}"
    for key, probe_result in zip(("a1", "a2", "b1", "b2"), probes):
        _, _, missing, margin, error = probe_result
        row[key+"_missing"] = missing
        row[key+"_min_solved_margin_px"] = None if margin is None else round(margin, 6)
        row[key+"_max_hit_m"] = None if error is None else round(error, 9)
    return row


def sweep(site):
    targets = [("core", h) for h in HEIGHTS]+[("wide", 0)]
    rows = {t: [] for t in targets}
    boxes = {g: grid(site, g == "wide") for g in ("core", "wide")}
    for epoch in "AB":
        with pair(site, epoch) as cams:
            for c in cams.values():
                for tag, h in targets:
                    xy = boxes[tag]
                    points = world(xy[:, 2], xy[:, 3], h)
                    rows[tag, h].append(probe(c, points, R+h))
                print(site, epoch, c.pid, "done", flush=True)
    return [summary(site, *t, rows[t]) for t in targets]


def mask_at(row, mode="safe", keys=("a1", "a2", "b1", "b2")):
    return reduce(operator.and_, [int(row[mode+"_"+key+"_hex"], 16) for key in keys], ALL)


def ranges(heights):
    out = []
    for h in heights:
        if not out or h != out[-1][1]+250:
            out.append([h, h])
        else:
            out[-1][1] = h
    return out


def stats(rows):
    core, (wide,) = [[r for r in rows if r["grid"] == tag] for tag in ("core", "wide")]
    require([r["h_m"] for r in core] == list(HEIGHTS) and wide["h_m"] == 0, "shell inventory")
    out = {}
    for mode in ("raw", "safe"):
        masks = {r["h_m"]: mask_at(r, mode) for r in core}
        require(all(masks[r["h_m"]].bit_count() == r[mode+"_AB"] for r in core), "counts")
        intersections = {}
        for band in (0, 1000, 11000):
            m = reduce(operator.and_, (v for k, v in masks.items() if abs(k) <= band))
            intersections[str(band)] = dict(count=m.bit_count(), hex=f"{m:027x}")
        out[mode] = dict(intersections=intersections,
                         all_105_discrete_m=ranges(k for k, v in masks.items() if v == ALL),
                         any_discrete_m=ranges(k for k, v in masks.items() if v),
                         wide_count=mask_at(wide, mode).bit_count())
    out["n_missing"] = sum(v for row in rows for k, v in row.items() if k.endswith("_missing"))
    out["max_hit_m"] = max((v for row in rows for k, v in row.items()
                            if k.endswith("_max_hit_m") and v is not None), default=None)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = []
    for key in SOURCE["sites"]:
        rows = sweep(key)
        print(key, json.dumps(stats(rows)), flush=True)
        data.extend(rows)
    save_csv("shells.csv", data, args.record)
