"""Additional 2011-only central texture check. No change to the original linearization."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from build import csv_text, json_text
from geometry import (anchor, basis, check_geometry, diagnostic_shift, intersect, solve, stats)
from runtime import (DEV, HERE, PAIRS, PREV, R, cameras, digest, require, rows, setup, strips)

POLICY = HERE/"central_protocol.json"
P = json.loads(POLICY.read_text(encoding="utf8"))
A, B = PAIRS["2011"]
W, H = P["search_half_width_height_px"]
K = P["window_radius_px"]


def crop(strip, center, dx, dy):
    first, data = strip
    j, i = center
    i -= first
    if i < dy or j < dx or i+dy >= len(data) or j+dx >= data.shape[1]:
        return None
    z = data[i-dy:i+dy+1, j-dx:j+dx+1]
    if (z < -32752).any():
        return None
    return z.astype("float32")


def peak(a, b, src, guess):
    template = crop(a, src, K, K)
    search = crop(b, guess, K+W, K+H)
    if template is None or search is None or template.std() == 0:
        return None, "mask", None, None
    m = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    i, j = np.unravel_index(m.argmax(), m.shape)
    best = float(m[i, j])
    if not (0 < i < 2*H and 0 < j < 2*W):
        return None, "border", best, None
    n = P["exclusion_half_width_px"]
    rest = m.copy()
    rest[max(0, i-n):i+n+1, max(0, j-n):j+n+1] = -np.inf
    margin = best-float(rest.max())
    if best < P["ncc_min"]:
        return None, "low", best, margin
    if margin < P["peak_margin_min"]:
        return None, "ambiguous", best, margin
    off = []
    for before, after in ((m[i, j-1], m[i, j+1]), (m[i-1, j], m[i+1, j])):
        denom = float(before)-2*best+float(after)
        if denom >= 0:
            return None, "curvature", best, margin
        off.append(.5*(float(before)-float(after))/denom)
    return guess+np.array([j-W, i-H])+off, "ok", best, margin


def match(cam, raw, origin, axes, x, y):
    p = origin + axes@[x, y, 0]
    u, g = [np.rint(cam[k].project(p)).astype(int) for k in (A, B)]
    v, reason, score, margin = peak(raw[A], raw[B], u, g)
    if v is None:
        return u, None, reason, score, margin, None
    back, why, _, _ = peak(raw[B], raw[A], np.rint(v).astype(int), u)
    if back is None:
        return u, None, "reverse_"+why, score, margin, None
    fb = np.linalg.norm(back-u)
    if fb > P["reverse_max_px"]:
        return u, None, "reciprocal", score, margin, fb
    return u, v, "ok", score, margin, fb


def check(pb, cams, data):
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    table, raw = strips(data, [A, B])
    check_geometry(pb, cams, table)
    ties = [t for t in rows(PREV/"tie_points.csv") if t["view1"] == A and t["view2"] == B]
    primary = intersect(pb, cams, raw, ties, "2011")
    ref = anchor(primary)
    rule = json.loads((HERE/"supplement.json").read_text(encoding="utf8"))
    diag, _ = diagnostic_shift(pb, cams, raw, ties, primary, rule)
    d = diag["add_to_projected_line_px"]
    origin = pb.geocentric(*DEV["center_lat_lon_e_deg"], R+ref["height_m"])
    axes = basis(origin)
    records = []
    side = P["grid_esu_m"]["east_south"]
    for y in side:
        for x in side:
            u, v, reason, score, margin, fb = match(cams, raw, origin, axes, x, y)
            rec = dict(seed_e_m=x, seed_s_m=y, sample1=int(u[0]), line1=int(u[1]), status=reason,
                       ncc=score, margin=margin, reciprocal_px=fb, sample2=None, line2=None,
                       east_m=None, south_m=None, up_m=None, height_m=None, gap_m=None,
                       angle_deg=None, shifted_gap_m=None, shifted_minus_raw_h_m=None)
            if v is not None:
                p, gap, theta = solve(pb, cams, A, B, u, v)
                q, alt, _ = solve(pb, cams, A, B, u-[0, d[A]], v-[0, d[B]])
                e, s, z = (p-origin)@axes
                rec.update(sample2=v[0], line2=v[1], east_m=e, south_m=s, up_m=z,
                           height_m=np.linalg.norm(p)-R, gap_m=gap, angle_deg=theta,
                           shifted_gap_m=alt, shifted_minus_raw_h_m=np.linalg.norm(q)-np.linalg.norm(p))
            records.append(rec)
    counts = {k: sum(r["status"] == k for r in records) for k in sorted(set(r["status"] for r in records))}
    report = dict(protocol_sha256=digest(POLICY), opencv=cv.__version__, counts=counts,
                  anchor_m=ref["height_m"], add_to_projected_line_px=d, samples={})
    for rad in DEV["affine_radii_m"]:
        ok = [r for r in records if r["status"] == "ok" and np.hypot(r["east_m"], r["south_m"]) <= rad]
        report["samples"][str(rad)] = dict(n=len(ok), inside_up12=sum(int(abs(r["up_m"]) <= 12) for r in ok),
            **{k: stats([r[k] for r in ok]) for k in ("height_m", "up_m", "ncc", "gap_m",
               "shifted_gap_m", "shifted_minus_raw_h_m") if ok})
    print("Central development screen", counts, flush=True)
    return {"central.csv": csv_text(records), "central.json": json_text(report)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path("."))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    pb, files, data = setup(args.shared)
    with cameras(pb, files, "grail") as cams:
        results = check(pb, cams, data)
    for name, text in results.items():
        if args.write:
            (HERE/name).write_text(text, encoding="utf8", newline="\n")
        else:
            require((HERE/name).read_bytes() == text.encode(), name+" mismatch")
