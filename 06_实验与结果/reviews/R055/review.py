"""Regenerate or check the scoped R055 numerical evidence."""
import argparse
import hashlib
import json

from noisy import REV, HERE, S, R, RAW, END, F, require
from inputs import tables, validate
from branches import continuous
from segments import verify_axis, offgrid, decimal
from separation import screen


def trend(m, cells, points):
    edge, frame = f"{m}/edge", f"{m}/frame"
    phases, events = {}, []
    for key in (frame, edge):
        cuts = cells[key]["crossings"]
        events.extend((z["center_units"][-1], key, z["k"]) for z in cuts)
        top = [points[key][0]["slope"][1]]+[z["derivative_right"][1] for z in cuts]
        bottom = [z["derivative_left"][0] for z in cuts]+[points[key][-1]["slope"][0]]
        phases[key] = [(F(a), F(b)) for a, b in zip(bottom, top, strict=True)]
    eidx = fidx = 0
    trend = []
    last = 0
    for end, key, old in sorted(events)+[(END, None, None)]:
        require(end-last > 2*R, "overlapping breakpoints")
        low = phases[edge][eidx][0]-phases[frame][fidx][1]
        high = phases[edge][eidx][1]-phases[frame][fidx][0]
        require(low > 0 or high < 0, "inconclusive derivative order")
        trend.append(dict(frame_k=fidx, edge_k=eidx, left=last, right=end,
                          gap_derivative=[decimal(low), decimal(high, True)]))
        if key == edge:
            require(eidx == old, "edge index")
            eidx += 1
        if key == frame:
            require(fidx == old, "frame index")
            fidx += 1
        last = end
    return trend


def run():
    curves, source, digest = tables()
    guard = screen()
    segments, comparisons, grids = verify_axis(source, guard)
    points, paths = {}, {}
    for key, seq in curves.items():
        h = int(key.endswith("/edge"))
        points[key] = validate(seq, h, source[key])
        paths[key] = continuous([(k, p) for k, p, _ in seq], h)
        c = paths[key]
        print(key, "samples", len(seq), "switches", len(c["crossings"]), "tubes", len(c["tubes"]),
              "splits", len(c["splits"]), flush=True)
    orders = {str(m): trend(m, paths, points) for m in (4, 8)}
    extra = offgrid(curves, paths, grids)
    return dict(revision=REV, inputs=digest, units=S, raw_scale=RAW, endpoint_radius=R, barriers=guard,
                figures=points, linear_envelopes=segments, comparisons=comparisons,
                continuation=paths, M_minus_star_trend=orders, fresh_1_3000=extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="update this directory's evidence.json only")
    args = parser.parse_args()
    data = run()
    path = HERE/"evidence.json"
    raw = (json.dumps(data, sort_keys=True, indent=2)+"\n").encode("utf-8")
    if args.write:
        path.write_bytes(raw)
    require(path.read_bytes() == raw, "replay")
    print("SHA-256", hashlib.sha256(raw).hexdigest())
    print("samples", sum(map(len, data["figures"].values())))
    print("comparisons", data["comparisons"])


if __name__ == "__main__":
    main()
