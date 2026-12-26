"""Rebuild or verify the frozen Giordano Bruno development geometry."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import scipy

from runtime import (PIDS, HERE, PREV, PAIRS, SOURCES, cameras, digest, require,
                     rows, setup, strips)
from geometry import (anchor, check_geometry, check_reserve, diagnostic_shift,
                      intersect, stats, transfer)
from local_model import local_model


def csv_text(items):
    output = io.StringIO()
    writer = csv.DictWriter(output, items[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in items:
        writer.writerow({k: round(float(v), 9) if isinstance(v, (np.floating, float)) else v
                         for k, v in row.items()})
    return output.getvalue()


def json_text(obj):
    data = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)
    return re.sub(r"\[\s+([^\[\]{}]+?)\s+\]", lambda m: "["+" ".join(m[1].split())+"]", data)+"\n"


def summarize(points, shifts):
    pairs, target = {}, {}
    for year in PAIRS:
        subset = [r for r in points if r["year"] == year]
        pairs[year] = dict(n=len(subset), n_valid_dn=sum(r["valid_dn"] for r in subset),
            within_128_m=sum(r["distance_m"] <= 128 for r in subset),
            **{f: stats([r[f] for r in subset]) for f in (
                "height_m", "gap_m", "angle_deg", "pred_minus_obs_l1_px", "pred_minus_obs_l2_px",
                "reproj1_px", "reproj2_px")})
    for pid in PIDS[2:]:
        subset = [r for r in shifts if r["target"] == pid]
        target[pid] = dict(n=len(subset), n_valid_pred_dn=sum(r["valid_pred_dn"] for r in subset),
            **{f: stats([r[f] for r in subset]) for f in (
                "obs_minus_pred_s_px", "obs_minus_pred_l_px", "error_px")})
    # One copy of each 3-D pair comparison, not one per target image.
    delta = {f: stats([r[f] for r in shifts if r["target"] == PIDS[2]])
             for f in ("east10_minus11_m", "south10_minus11_m", "up10_minus11_m")}
    return dict(pairs=pairs, transfer=target, stereo_delta_esu=delta)


def compute(shared, fetch):
    pb, files, data = setup(shared, fetch)
    table, img = strips(data)
    rules = json.loads((HERE/"supplement.json").read_text(encoding="utf8"))
    inputs = {p.name: digest(p) for p in [HERE/"protocol.json", HERE/"supplement.json", HERE/"kernels.csv",
              *(PREV/f for f in ("scenes.csv", "strips.csv", "tie_points.csv", "joint_tracks.csv", "downloads.csv"))]}
    report = dict(input_sha256=inputs, source_sha256=SOURCES, versions=dict(
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
        spiceypy=pb.sp.__version__, cspice=pb.sp.tkvrsn("TOOLKIT")), solutions={})
    outputs = {}
    points = {}
    for sol in ("grail", "regular"):
        with cameras(pb, files, sol) as cams:
            attitude = check_geometry(pb, cams, table)
            print(sol, "coverage, timing, orientation and pixel closure passed", flush=True)
            ties = rows(PREV/"tie_points.csv")
            primary = intersect(pb, cams, img, ties, "2011")
            if sol == "grail":
                a = report["anchor"] = anchor(primary)
                print("Primary-only anchor", a["height_m"], flush=True)
                model, quality = local_model(pb, cams, a["height_m"], table)
                outputs["coefficients.json"] = json_text(model)
                outputs["validation.json"] = json_text(quality)
                report["line_diagnostic"], changed = diagnostic_shift(pb, cams, img, ties, primary, rules)
                outputs["line_diagnostic.csv"] = csv_text(changed)
                print("Local cameras and 2011-only diagnostic done", flush=True)
            b = {p: cams[p].project(np.array(model["origin_m"])) for p in PIDS}
            report_sol = dict(scenes=attitude, origin_uv=b)
            report_sol["reserve"], sites = check_reserve(pb, cams, table)
            if sol == "grail":
                outputs["reserved_sites.csv"] = csv_text(sites)
            else:
                require(csv_text(sites) == outputs["reserved_sites.csv"], "changed sites")
            points[sol] = primary+intersect(pb, cams, img, ties, "2010")
            shifts = transfer(pb, cams, img, rows(PREV/"joint_tracks.csv"))
            report_sol.update(summarize(points[sol], shifts))
            report["solutions"][sol] = report_sol
            outputs[sol+"_points.csv"] = csv_text(points[sol])
            outputs[sol+"_cross.csv"] = csv_text(shifts)
    report["regular_minus_grail_height_m"] = {year: stats([
        x["height_m"]-y["height_m"] for x, y in zip(points["regular"], points["grail"], strict=True)
        if x["year"] == year]) for year in PAIRS}
    outputs["geometry.json"] = json_text(report)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path("."),
                        help="repository with 04_月球数据/orbit and shared local/ data")
    parser.add_argument("--fetch", action="store_true", help="download only missing SPICE kernels")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true", help="byte-for-byte replay in the recorded environment")
    args = parser.parse_args()
    result = compute(args.shared, args.fetch)
    for name, text in result.items():
        path = HERE/name
        if args.write:
            path.write_text(text, encoding="utf8", newline="\n")
        else:
            require(path.read_bytes() == text.encode(), "different output: "+name)
    print(len(result), "outputs", "verified" if args.check else "written")
