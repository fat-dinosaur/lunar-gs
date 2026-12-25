"""Reproduce the development-only row diagnostic for L03 and R03."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from a11_coarse import P, open_coarse, Projector
from coarse_io import HERE, build, direction, load_view, pb, plan_view, planning_points
from coarse_match import LOW, HIGH
from verify import encode


def diagnose(reader, spec):
    key, cam, lon, lat, side = spec
    if reader.role != "fit" or key not in ("L03", "R03") or side != 80:
        raise ValueError("only the two fixed fit blocks")
    axes = build.basis(pb.geocentric(lat, lon, 1.))
    points = planning_points(axes, side, reader.bounds, reader.guard)
    views = [plan_view(reader.cams[p+cam], points, reader.bounds, reader.guard)
             for p in P["scene_prefix"]]
    for v in views:
        load_view(reader.folder, v)
    rows = []
    heights = np.arange(LOW, HIGH+1, 1.)
    for s, e in product([-20, 20], repeat=2):
        basis = build.basis(direction(axes, e, s))
        proj = [Projector(v, basis) for v in views]
        x, y = [p.patches(heights, 1).reshape(-1, 33, 33) for p in proj]
        peaks = []
        for dy in range(-14, 15):
            a = x[:, max(0, -dy):min(33, 33-dy)].copy()
            b = y[:, max(0, dy):min(33, 33+dy)].copy()
            a -= a.mean((1, 2), keepdims=True)
            b -= b.mean((1, 2), keepdims=True)
            z = (a*b).sum((1, 2))/np.sqrt((a*a).sum((1, 2))*(b*b).sum((1, 2)))
            peaks.append((float(z.max()), float(heights[z.argmax()]), dy))
        peak, h, shift = max(peaks)
        raw = proj[1].exact(h, s=.6*shift)-proj[1].exact(h)
        rows.append(dict(id=key, east_m=e, south_m=s, best_m=h, grid_dy=shift,
                         line_offset_px=float(raw[1]), zncc=peak, unshifted=peaks[14][0]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--policy-root", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with open_coarse(args.local, policy_root=args.policy_root) as batch:
        rows = []
        for idx in (2, 7):
            data = diagnose(batch, P["blocks"][idx])
            rows.extend(data)
            delta = round(float(np.median([x["line_offset_px"] for x in data])))
            print(data[0]["id"], "second-view line offset px", delta)
    path = HERE/"line_diagnostic.csv"
    if args.write:
        path.write_text(encode(rows), encoding="utf-8", newline="\n")
    elif path.read_bytes() != encode(rows).encode():
        raise SystemExit("row diagnostic changed")
