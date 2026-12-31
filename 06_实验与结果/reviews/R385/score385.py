"""R385 local scoring of sealed official E077 left reloads. No training. No role pruning."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"R378")]
import material as m
import archive77 as ar
import score378 as old

need, count = m.need, m.count

PRIOR = {"keep":"keep", "window":"window", "volume":"volume", "plane_legacy":"plane",
         "thin_legacy":"thin"}


def preflight(run, previous, photo):
    # Require the code, receipts and independent acceptance to predate collection.
    paths = [HERE/k for k in ("PLAN.md", "PREFLIGHT.md", "material.py", "execution.py",
             "projection.py", "projection.json", "material.json", "execution.json",
             "score385.py", "test385.py")]+[Path(ar.__file__)]
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=m.ROOT).decode().strip()
    names = [p.relative_to(m.ROOT).as_posix() for p in paths]
    git("ls-files","--error-unmatch","--",*names)
    need(not git("status","--porcelain","--",*names), "uncommitted checks")
    main, _, _ = m.sealed(run, previous, photo)
    a, b = m.load(HERE/"material.json"), m.load(HERE/"execution.json")
    moves = ar.action(a, b)
    need(list(ar.INITIAL)==main["config"]["roles"] and ar.TRAIN==m.TRAIN
         and b["physical_runs"]==48 and len(b["orders"])==8, "whole panel")
    diag = m.load(HERE/"projection.json")
    for fam in ar.FAMILIES:
        need(moves[fam]["visible"] and diag["roles"][fam+"_joint"]["moved"]==moves[fam]["moved"],
             "eligibility")
    h = main["files"]
    h0 = m.load(m.REC/"E076/predictions.json")["files"]
    need(all(h0[v+"/init_view.npz"]==h[k+"/init_view.npz"] for k,v in PRIOR.items()),
         "previous left controls")
    return h


def frame(run, sig, role, half):
    path = ("base_view.npz" if role=="base" else role+"/init_view.npz" if role in ar.INITIAL
            else role+"/final_view.npz")
    v = old.c.checked_arrays(run/path, sig[path], ("z","alpha"))
    return old.disparity(v["z"].astype(float),v["alpha"].astype(float),half)


def reversals(a, b, ref, y, x, target, ix):
    # a,b,ref in m and y,x their signed differences, based on endpoint pairs.
    change = (abs(b-ref)-abs(a-ref)).ravel()*1000
    both = np.isfinite(change[ix[0]]) & np.isfinite(change[ix[1]])
    minimum = np.minimum(change[ix[0]], change[ix[1]])
    ok = both & (minimum >= -ar.EPS)
    harm = (abs(y-target)-abs(x-target))*1000 > ar.EPS
    return dict(points_not_worse=count(ok), edge_reversal=count(ok & harm),
                edge_reversal_exact=count(both & (minimum >= 0) & harm),
                both_better_harm=count(both & (minimum > ar.EPS) & harm))


def batch(panel, maps, new, pairs, band, half, initial):
    masks = old.support(panel)
    z = {a:panel.read(d)[1] for a,d in maps.items()}
    full = {} if half else {a:panel.score(maps[a]) for a in new}
    for key in ar.PRIMARY if half else ar.GROUPS:
        ix = masks[key]
        truth = old.sample(panel.z,ix)
        values = {a:old.sample(v,ix) for a,v in z.items()}
        px = {a:d.ravel()[ix[0]]-panel.d.ravel()[ix[0]] for a,d in maps.items()} if len(ix)==1 else {}
        for a in new:
            out = old.single(values[a], truth, px.get(a))
            if not half:
                independent = old.component(full[a], key)
                need(all(independent[k]==out[k] for k in ("n","missing","answered")), "R359 support")
                if out["n"]:
                    need(abs(independent["capped_mm"]-out["capped_mm"]) < ar.EPS, "R359 cost")
                for k in ("signed_scale","residual_rms_mm","ref_rms_mm","sign_resolved"):
                    if k in independent:
                        out[k] = independent[k]
            yield old.row("half" if half else "score", a, band, key, out)
        if half:
            continue
        if len(ix)==3:
            flat = np.zeros_like(truth)
            if initial:
                yield old.row("score","flat",band,key,old.single(flat,truth))
            if key=="relief":
                for a in new:
                    yield old.row("pair", a, band, key, old.pair(values[a],flat,truth), "flat")
        if key in ar.PRIMARY or (key in ar.DIRS and band=="pooled"):
            for a,b in pairs:
                out = old.pair(values[a], values[b], truth, px.get(a), px.get(b))
                if key=="edge_fine":
                    out.update(reversals(z[a],z[b],panel.z,values[a],values[b],truth,ix))
                yield old.row("pair",a,band,key,out,b)


def closure(rows):
    old.closure(rows)
    home = m.REC/"E076"
    need(m.sha(home/"trials.csv")==m.load(home/"manifest.json")["outputs"]["trials.csv"], "E076 archive")
    prev = {tuple(row[k] for k in ar.ID):row for row in ar.parse((home/"trials.csv").read_bytes())}
    checks = 0
    label = {**{k:v+"_init" for k,v in PRIOR.items()}, "base":"base","legacy":"legacy","flat":"flat"}
    for r in rows:
        if r["kind"]=="pair" or r["method"] not in label:
            continue
        v = {**r, "method":label[r["method"]]}
        ref = prev[tuple(v[k] for k in ar.ID)]
        need(v.keys()==ref.keys() and all(abs(x-ref[k])<=ar.EPS for k,x in v.items() if k not in ar.ID),
             "E076 consistency "+r["method"]+" "+r["scope"])
        checks += 1
    expected = sum(k!="pair" and a in label for k,a,_,_,_ in ar.keyset())
    need(checks==expected, "E076 count")
    print("E073 closure 336 values, E076 closure", checks, "rows", flush=True)


def measure(run, previous, polar):
    h = preflight(run, previous, polar/"run/inputs/A_30.npz")
    scene = old.reader.load_scene(polar)
    rows = []
    initial = ar.INITIAL+("base","legacy")
    groups = [initial]+[tuple(ar.block(i,x) for x in ar.TRAIN) for i in ar.BLOCKS]
    for half in (False, True):
        for n, names in enumerate(groups):
            new = tuple(a for a in names if not (half and a=="legacy"))
            pairs = [] if half else [(a,b) for a,b in ar.PAIRS if a in new]
            used = tuple(dict.fromkeys((*new, *(b for a,b in pairs))))
            maps = {a:scene.original if a=="legacy" else frame(run,h,a,half) for a in used}
            for band in ar.BANDS:
                rows.extend(batch(old.panels(scene,band), maps, new, pairs, band, half, n==0))
            print("half" if half else "official", n, len(new), "complete", flush=True)
            del maps
    closure(rows)
    ar.validate(rows)
    need(m.sealed(run,previous,polar/"run/inputs/A_30.npz")[0]["files"]==h,"source drift")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "previous", "polar"):
        p.add_argument(k, type=Path)
    p.add_argument("--save",action="store_true")
    a = p.parse_args()
    targets = {s:HERE/("raw_"+s+".csv") for s in ar.SHEETS}
    if a.save:
        need(not any(f.exists() for f in targets.values()), "existing output")
    tables = ar.sheets(measure(a.run,a.previous,a.polar))
    for s, data in tables.items():
        if a.save:
            with targets[s].open("xb") as f:
                f.write(data)
        else:
            need(targets[s].read_bytes()==data, "reproduction "+s)
    ar.assemble()
    print("All signed-scan summaries matched." if not a.save else "All tables sealed.")


if __name__=="__main__":
    main()
