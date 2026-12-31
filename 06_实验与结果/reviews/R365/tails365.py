"""开分后反证，不进入 E074 主判据。量化封顶与不封顶变号由哪些误差层产生。"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score365 import archive, check_close, count, response, score333, scoring, taps
from verify365 import load, need, package, seals, sha


def breakdown(polar, run):
    lock = seals(polar/"run/inputs/A_30.npz", run)
    home = archive.HOME
    need(sha(home/"summary.json") == load(home/"manifest.json")["outputs"]["summary.json"],
         "formal table")
    result = load(home/"summary.json")
    scene = score333.load_scene(polar)
    p = scoring.Panel(roi=scene.windows["pooled"], q=scene.q, terrain=scene.tt,
                      ref_z_m=scene.z, ref_d_px=scene.d, old_d_px=scene.original,
                      fb_px_m=scene.fb, bound_m=None)
    z = {k: scoring.depth(package(run, lock, k, "d")[0], p.fb) for k in ("field", "ablation")}
    table = {}
    for k, ix in taps(p).items():
        if k not in result["field_vs"]["ablation"]:
            continue
        truth = response(p.z, ix)
        a, b = (abs(response(z[t], ix)-truth) for t in ("field", "ablation"))
        need(np.all(np.isfinite(a+b)), "requires both full")
        cap = np.minimum(b, 1.)-np.minimum(a, 1.)
        raw = b-a
        pieces = {}
        for lab, m in (("both_within", (a <= 1) & (b <= 1)),
                       ("field_recovers", (a <= 1) & (b > 1)),
                       ("field_harms", (a > 1) & (b <= 1)),
                       ("both_exceed", (a > 1) & (b > 1))):
            pieces[lab] = dict(n=count(m), cap_mm=float(cap[m].sum()*1000/len(a)),
                               raw_mm=float(raw[m].sum()*1000/len(a)))
        need(sum(v["n"] for v in pieces.values()) == len(a), "partition")
        check_close(sum(v["cap_mm"] for v in pieces.values()),
                    result["field_vs"]["ablation"][k]["gain_mm"], "cap")
        check_close(sum(v["raw_mm"] for v in pieces.values()),
                    result["cases"]["ablation"][k]["complete_mae_mm"]
                    -result["cases"]["field"][k]["complete_mae_mm"], "raw")
        table[k] = pieces
        if k == "relief":
            # 反方提出的第二种事后切法。分组变量是单点轴误差，不是起伏误差。
            high = np.logical_or.reduce([abs(y-p.z) > 1 for y in z.values()])
            touched = np.logical_or.reduce([high.ravel()[i] for i in ix])
            split = {}
            for label, flag in (("any_bad_depth", touched), ("all_within", ~touched)):
                split[label] = dict(n=count(flag), cap_mm=float(cap[flag].sum()*1000/len(cap)),
                                    raw_mm=float(raw[flag].sum()*1000/len(raw)))
            need(sum(x["n"] for x in split.values()) == len(a), "relief denominator")
            for unit in ("cap_mm", "raw_mm"):
                check_close(sum(x[unit] for x in split.values()), sum(x[unit] for x in pieces.values()),
                            "endpoint contributions")
            table["relief_by_endpoint"] = split
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("polar", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    path = HERE/"tails.json"
    data = archive.binary(breakdown(args.polar, args.run))
    if args.save:
        with path.open("xb") as f:
            f.write(data)
    else:
        need(data == path.read_bytes(), "tails")
    print("R365 tail partition OK")
