"""Development-only baseline and attitude diagnostics, independent of target score values."""
import argparse
from pathlib import Path
import csv
from itertools import combinations

from gb_score import HERE, ORDER, gb, np, open_scoring
from score_source import emit, table


def angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a@b))


def bounds(x):
    return dict(zip(("p10", "median", "p90"), np.percentile(x, [10, 50, 90]).tolist()))


def geometry(scorer):
    out, summary = [], {}
    for key in ORDER:
        if key not in scorer.sources:
            out.append(dict(site=key, status=scorer.lock[key]["source_status"]))
            continue
        _, model = scorer.site(key)
        p, axes = np.array(model["origin_m"]), np.array(model["axes"])
        state = []
        for pid in gb.PIDS:
            c = scorer.cams[pid]
            line = c.project(p)[1]
            center = c.pose(line)[0]
            sun = scorer.pb.sp.spkpos("SUN", c.et(line), scorer.pb.FRAME, "NONE", "MOON")[0]*1000-p
            look = center-p
            v = look@axes
            # At fixed native pixel the ray is straight. Its tangent-plane displacement
            # per metre up is v_xy / v_z. No finite-baseline approximation is required.
            state.append((look, v[:2]/v[2], angle(p, sun), angle(p, look), angle(sun, look)))
        for i, j in combinations(range(4), 2):
            a, b = state[i], state[j]
            out.append(dict(site=key, status="ok", pair=str(i)+str(j),
                convergence_deg=angle(a[0], b[0]), baseline_km=np.linalg.norm(a[0]-b[0])/1000,
                horizontal_m_per_up_m=np.linalg.norm(a[1]-b[1]),
                equivalent_grid_px_per_up_m=np.linalg.norm(a[1]-b[1])/gb.GRID,
                incidence_i=a[2], incidence_j=b[2], emission_i=a[3], emission_j=b[3],
                phase_i=a[4], phase_j=b[4], abs_phase_diff_deg=abs(a[4]-b[4])))
    for pair in ("01", "23", "02", "13", "03", "12"):
        good = [r for r in out if r.get("pair") == pair]
        summary[pair] = {k: bounds([r[k] for r in good]) for k in good[0]
                         if k not in ("site", "pair", "status")}
    return out, summary


def records(filename):
    with (HERE.parent/"transfer"/filename).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ray_checks(s):
    # Old development correspondences only, read after source and score locks.
    # These matches must never be used for correcting the targets.
    out = {}
    ties = records("tie_points.csv")
    for tag, ids in (("01", gb.PRIMARY), ("23", gb.SECONDARY)):
        cam1, cam2 = (s.cams[p] for p in ids)
        values = []
        for row in ties:
            if (row["view1"], row["view2"]) != ids:
                continue
            a, b = [[float(row["sample"+k]), float(row["line"+k])] for k in "12"]
            point, gap, theta = s.pb.triangulate(cam1.ray(*a), cam2.ray(*b))
            e, f = cam1.project(point)-np.array(a), cam2.project(point)-np.array(b)
            values.append(dict(gap_m=gap, angle_deg=theta, ds1_px=e[0], dl1_px=e[1],
                               ds2_px=f[0], dl2_px=f[1], abs_relative_line_px=abs(e[1]-f[1])))
        if len(values) != 101:
            raise ValueError("development tie set changed")
        out[tag] = dict(n=len(values), **{k: bounds([r[k] for r in values]) for k in values[0]})
    tracks = records("joint_tracks.csv")
    if len(tracks) != 98:
        raise ValueError("development tracks changed")
    for pid in gb.SECONDARY:
        err = []
        for row in tracks:
            obs = {p: np.array([float(row[p+"_sample"]), float(row[p+"_line"])]) for p in gb.PIDS}
            point, _, _ = s.pb.triangulate(*(s.cams[p].ray(*obs[p]) for p in gb.PRIMARY))
            d = obs[pid]-s.cams[pid].project(point)
            err.append([d[0], d[1], np.linalg.norm(d)])
        out[pid] = dict(n=len(err), **{k: bounds(v) for k, v in
            zip(("obs_minus_pred_s_px", "obs_minus_pred_l_px", "norm_px"), np.array(err).T)})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, default=Path("local"))
    p.add_argument("--shared", type=Path, default=Path("."))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    with open_scoring(args.local, shared=args.shared) as scorer:
        data, pairs = geometry(scorer)
        diagnostic = dict(pairs=pairs, development_only=ray_checks(scorer))
        if set(scorer._strips) != set(gb.PRIMARY):
            raise RuntimeError("no target image data expected")
    for name, buf in (("geometry.csv", table(data)), ("geometry.json", emit(diagnostic))):
        path = HERE/name
        if args.write:
            path.write_bytes(buf.encode())
        elif path.read_bytes() != buf.encode():
            raise ValueError(name)
