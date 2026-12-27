"""Offline scoring. Only this stage compares selected coefficient IDs against the analytic fields."""
from pathlib import Path
from functools import lru_cache
from itertools import product
import csv
import io
import json
import sys
import os
for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from camera import ANCHORS, WIDTHS, need
from forward import TERRAINS, MODES, truth
from inverse import candidate, model, FAMILIES, IDS

AXIS = (np.arange(64) + .5)/32 - 1
XY = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)
Q = ANCHORS
COMPARE = ("TF", "GT", "PT", "GP")
SIDES = ("7", "6")


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def mean(x):
    a = [v for v in x if v is not None]
    return sum(a)/len(a) if a else None


def demean(x):
    return x - x.mean()


def residual(x):
    """Orthogonal removal of the fitted constant and EN linear component on the symmetric grid."""
    f = demean(x)
    slope = (f @ XY)/np.sum(XY**2, axis=0)
    return f - XY @ slope, slope


@lru_cache(256)
def reference(g, name, width):
    z = truth(g, name, *XY.T*(width/2))[0]
    zq = truth(g, name, *Q.T*(width/2))[0]
    return z, zq, residual(z)[0]


@lru_cache(1024)
def surface(cid):
    return model(cid, XY), model(cid, Q, True)


def errors(g, name, width, cid):
    z, zq, r = reference(g, name, width)
    a, b = surface(cid)
    h, tx, ty, d, basis = candidate(cid)
    e = a - z
    centered = demean(e)
    rem, slope = residual(e)
    rel, tilt, shape = rms(centered), rms(XY @ slope), rms(rem)
    need(abs(rel**2 - tilt**2 - shape**2) < 1e-9, "orthogonal decomposition")
    slope = slope/(width/2)
    return dict(h=h, a=tx, b=ty, d=d, basis=basis, center=h+d-float(zq[24]),
                bias=float(e.mean()), absolute=rms(e), relative=rel, tilt=tilt, shape=shape,
                east=float(slope[0]), north=float(slope[1]), slope=float(np.linalg.norm(slope)),
                anchors=rms(demean(b - zq)), gain=float(r @ (rem+r)/(r @ r)) if rms(r) > 1e-10 else None,
                h_edge=abs(h) == 10, tilt_edge=max(abs(tx), abs(ty)) == 4, d_edge=abs(d) == 4)


def read_case(row, g, name, mode, width, family):
    need((int(row["g"]), row["terrain"], row["condition"], int(row["width"]), row["family"])
         == (g, name, mode, width, family), "unexpected case order")
    out = dict(g=g, terrain=name, condition=mode, width=width, family=family)
    fits, train, val, edge, ids = [], [], [], [], []
    eligible = []
    budget = IDS[FAMILIES.index(family)]
    for side in SIDES:
        cid = int(row["id"+side])
        count, ties = int(row["count"+side]), int(row["ties"+side])
        t, v = row["train"+side], row["verify"+side]
        need(0 <= ties <= count <= len(budget), "denominator")
        need((cid == -1 and not t and not v and not count) or
             (cid in budget and t != "" and ties > 0), "candidate membership")
        ids.append(cid)
        eligible.append(count)
        train.append(float(t) if t else None)
        val.append(float(v) if v else None)
        if cid != -1:
            fits.append(errors(g, name, width, cid))
            edge.append(surface(cid)[1])
    score = min(v if v is not None else -1. for v in val)
    wrong = [float(row[f"wrong{i}"]) for i in range(1, 8)]
    need(all(np.isfinite(v) and abs(v) < 1 + 1e-12
             for v in train + val + wrong if v is not None), "correlation")
    complete = None not in train + val
    out.update(score=score, wrong=wrong, valid=complete, verify=val, train=train, eligible=eligible,
               ids=ids, winner=False, gap=None, gap_centered=None, fits=fits if len(fits) == 2 else [])
    if len(fits) == 2:
        gap = edge[0] - edge[1]
        out.update(gap=float(np.max(abs(gap))), gap_centered=rms(demean(gap)))
        out["winner"] = bool(complete and min(train + val) >= .96 and out["gap"] <= 4.)
    return out


def all_cases():
    cases = []
    with (HERE/"predictions.csv").open(encoding="ascii", newline="") as f:
        seq = csv.DictReader(f)
        for g, name, mode, width in product(range(15), TERRAINS, MODES, WIDTHS):
            cases.append({s: read_case(next(seq), g, name, mode, width, s) for s in FAMILIES})
        need(next(seq, None) is None, "extra predictions")
    return cases


def model_summary(rows):
    fits = [r for r in rows if r["fits"]]
    members = [v for r in fits for v in r["fits"]]
    result = dict(n=len(rows), complete=sum(r["valid"] for r in rows), estimable=len(fits),
                  witness=sum(r["winner"] for r in rows), score=mean(r["score"] for r in rows),
                  best_wrong=mean(max(r["wrong"]) for r in rows),
                  eligible7=sum(r["eligible"][0] for r in rows), eligible6=sum(r["eligible"][1] for r in rows),
                  gap=mean(r["gap"] for r in fits), gap_centered=mean(r["gap_centered"] for r in fits))
    for i, side in enumerate(SIDES):
        result["verify"+side] = mean(r["verify"][i] for r in rows)
        result["drop"+side] = mean(r["train"][i] - r["verify"][i]
                                   for r in rows if r["verify"][i] is not None)
        for key in ("bias", "center", "relative", "shape", "east", "north", "gain"):
            result[key + side] = mean(r["fits"][i][key] for r in fits)
    for key in ("relative", "absolute", "tilt", "shape", "anchors", "slope", "bias", "center"):
        result[key] = mean(max(abs(z[key]) for z in r["fits"]) for r in fits)
    for key in ("h_edge", "tilt_edge", "d_edge"):
        result[key] = sum(v[key] for v in members)
    gains = [v["gain"] for v in members if v["gain"] is not None]
    result.update(nonplanar_directions=len(gains), reverse=sum(x < -1e-10 for x in gains),
                  lost=sum(abs(x) <= 1e-10 for x in gains), gain=mean(gains))
    return result


def difference(pair, contrast):
    a, b = (pair[c] for c in contrast)
    o = dict(ds=a["score"]-b["score"], valid=a["valid"] and b["valid"],
             witness=a["winner"], both=a["winner"] and b["winner"],
             wrong=[m-n for m, n in zip(a["wrong"], b["wrong"])])
    if a["fits"] and b["fits"]:
        for key in ("relative", "shape", "tilt", "bias", "anchors"):
            x = [abs(t[key]) for t in a["fits"]]
            y = [abs(t[key]) for t in b["fits"]]
            o[key] = max(x) - max(y)
            o[key+"_both"] = [m-n for m, n in zip(x, y)]
    return o


def compare(rows):
    geom = [r for r in rows if "relative" in r]
    gains = [r for r in geom if r["ds"] > 1e-6]
    bad = [r for r in gains if min(r["relative_both"]) > .01]
    good = [r for r in gains if max(r["relative_both"]) < -.01]
    ds = mean(r["ds"] for r in rows)
    valid_ds = mean(r["ds"] for r in rows if r["valid"])
    delta_wrong = [mean(r["wrong"][j] for r in rows) for j in range(7)]
    wins = sum(r["ds"] > 0 for r in rows)
    result = dict(n=len(rows), valid=sum(r["valid"] for r in rows), estimated=len(geom),
                  ds=ds, valid_ds=valid_ds, strict_win=wins, wrong_max=max(delta_wrong),
                  gains=len(gains), agree=len(good), counter=len(bad),
                  mixed=len(gains)-len(bad)-len(good), scored_counter=sum(r["valid"] for r in bad),
                  witness_counter=sum(r["witness"] for r in bad), both_witness_counter=sum(r["both"] for r in bad),
                  shape_counter=sum(min(r["shape_both"]) > .01 for r in gains),
                  shape_agree=sum(max(r["shape_both"]) < -.01 for r in gains))
    for k in ("relative", "shape", "tilt", "bias", "anchors"):
        result["d_"+k] = mean(r[k] for r in geom)
        result["improve_"+k] = sum(r[k] < 0 for r in geom)
    if len(rows) == 15:
        result["score_pass"] = int(ds > 0 and valid_ds is not None and valid_ds > 0 and
                                   wins >= 9 and ds > max(delta_wrong))
        result["terrain_pass"] = int(len(geom) == 15 and result["d_relative"] < 0 and
                                     result["improve_relative"] >= 9)
        result.update({f"d_wrong{i+1}": d for i, d in enumerate(delta_wrong)})
    return result


def compact(case):
    return {k: v for k, v in case.items() if k not in ("wrong", "eligible")}


def example(items, key):
    def one(it):
        p, r = it
        return {"change": r, "candidate": compact(p[key[0]]), "baseline": compact(p[key[1]])}
    if not items:
        return None
    return {"first": one(items[0]), "worst": one(max(items, key=lambda z: min(z[1]["relative_both"])))}


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def summarize():
    cases = all_cases()
    models, contrasts = [], []
    overall, examples = {}, {}
    for width in WIDTHS:
        sub = [p for p in cases if p["F"]["width"] == width]
        overall[width] = {}
        for name, mode in product(TERRAINS, MODES):
            ss = [p for p in sub if p["F"]["terrain"] == name and p["F"]["condition"] == mode]
            need(len(ss) == 15, "layer")
            for key in FAMILIES:
                models.append(dict(width=width, terrain=name, condition=mode, family=key,
                                   **model_summary([p[key] for p in ss])))
            for key in COMPARE:
                contrasts.append(dict(width=width, terrain=name, condition=mode, comparison=key,
                                      **compare([difference(p, key) for p in ss])))
        for key in COMPARE:
            items = [(p, difference(p, key)) for p in sub]
            bad = [(p, r) for p, r in items if r["ds"] > 1e-6 and
                   "relative" in r and min(r["relative_both"]) > .01]
            examples[f"{width}/{key}"] = example(bad, key)
            layer = [r for r in contrasts if r["width"] == width and r["comparison"] == key]
            overall[width][key] = dict(**compare([r for p, r in items]),
                                       passes=sum(r["score_pass"] for r in layer),
                                       both_pass=sum(r["score_pass"]*r["terrain_pass"] for r in layer))
        for key in FAMILIES:
            overall[width][key] = model_summary([p[key] for p in sub])
    return {"models.csv": csv_text(models), "layers.csv": csv_text(contrasts),
            "summary.json": json.dumps(overall, indent=2, allow_nan=False) + "\n",
            "counterexamples.json": json.dumps(examples, indent=2, allow_nan=False) + "\n"}


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "evaluate.py [--record]")
    for name, text in summarize().items():
        path = HERE/name
        if "--record" in sys.argv:
            with path.open("x", encoding="ascii", newline="\n") as f:
                f.write(text)
        else:
            need(path.read_text("ascii") == text, name)
        print(name, len(text))
