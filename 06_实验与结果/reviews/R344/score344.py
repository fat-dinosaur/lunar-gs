"""R344 验签后调用 R333。只在独立评价进程中运行。"""
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"R333")]
import render344 as r
import score333 as evaluation
from geometry333 import count, validity


FROZEN = "107de7b13228afa7ec24f2dd725432ed1fa483d09526e39c5d7ee1ec0140fc04"
RECORD = HERE.parents[1]/"records"/"E062"
SUMMARY = "e49309a37b61554060f4df465f3622c0c82bae344863dc53ed237afac76f3200"
EVALUATOR = {"score333.py": "6c8f97a6f2ee46c488d9a63aca072428966e45ae3d9134df8aa4ac08d38d414e",
             "geometry333.py": "447a95eb8c968db341c9a61250534de32b35359a0b6b331e1e3cbe7f2061265c"}


def validated(source):
    r.need(r.code_hash(HERE/"seal.json") == FROZEN, "封存签名不符")
    seal = json.loads((HERE/"seal.json").read_bytes())
    r.need(r.code_hash(HERE/"render344.py") == seal["code"], "合成代码已变更")
    r.need(r.code_hash(HERE/"PLAN.md") == seal["plan"], "判据已变更")
    for name, expected in EVALUATOR.items():
        r.need(r.code_hash(HERE.parent/"R333"/name) == expected, "R333 代码已变更")
    h = seal["predictions"]
    r.need(set(h) == {*r.LEFT, r.AUX}, "封存清单不全")
    pred = {name: source/(name+".npz") for name in r.LEFT}
    aux = r.arrays(source/"proxy.npz", h[r.AUX], ("sigma", "right_z", "right_alpha"))
    r.need(all(x.shape == (r.H, r.W) and np.isfinite(x).all() for x in aux.values()), "附加数组")
    r.need((aux["sigma"] >= 0).all(), "负离散度")
    first = evaluation.prediction(pred["center"], h["center"])
    for name in ("lambda0", "lambda03"):
        other = evaluation.prediction(pred[name], h[name])
        r.need(all(np.array_equal(other[k], first[k]) for k in ("alpha", "image")),
               "中心序共享权或灰度发生变化")
    return seal, pred, aux


def mean_rank(x):
    """升序平秩，秩从 1 开始。"""
    _, inv, freq = np.unique(x, return_inverse=True, return_counts=True)
    return (freq.cumsum()-(freq-1)/2)[inv]


def spearman(x, y):
    if len(x) < 2:
        return None
    a = mean_rank(x)
    b = mean_rank(y)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.sqrt((a@a)*(b@b)))
    return float(a@b/denominator) if denominator else None


def sample_right(value, good, disparity, valid_left):
    """只在左深可用处求横向插值，整数投影只要求一个正权邻点。"""
    w = value.shape[1]
    p = np.arange(w)[None, :]-disparity
    inside = valid_left & (p >= 0.) & (p <= w-1)
    y, x = np.nonzero(inside)
    lo = np.floor(p[y, x]).astype(int)
    frac = p[y, x]-lo
    hi = lo+(frac > 0)
    support = np.zeros_like(inside)
    support[y, x] = good[y, lo] & good[y, hi]
    values = np.zeros_like(value)
    values[y, x] = value[y, lo]*(1-frac)+value[y, hi]*frac
    return values, support


def ranking(scene, left, aux):
    z = left["z"]
    d, modes = validity(z, left["alpha"])
    ok = modes["positive"]
    _, right_mode = validity(aux["right_z"], aux["right_alpha"])
    right, b = sample_right(aux["right_z"], right_mode["positive"], d, ok)
    light, c = sample_right(scene.right, scene.vr, d, ok)
    supports = dict(A=ok & np.isfinite(aux["sigma"]), B=b, C=c & scene.vl,
                    D=scene.vl & np.isfinite(left["image"]))
    vals = dict(A=aux["sigma"], B=abs(z-right), C=abs(scene.left-light),
                D=abs(scene.left-left["image"]))
    common = np.logical_and.reduce(list(supports.values()))
    error = abs(z-scene.z)

    def one(mask):
        take = mask & common
        rho = {k: spearman(v[take], error[take]) for k, v in vals.items()}
        return dict(n=count(mask), individual={k: count(mask & s) for k, s in supports.items()},
                    common=count(take), omitted=count(mask & ~common), rho=rho)
    result = {}
    for name, win in scene.windows.items():
        main = scene.domains(win)["main"]
        result[name] = dict(main=one(main), fine=one(main & scene.fine))
    return result


def flatten(report):
    for method in r.LEFT:
        data = report["methods"][method]
        for mode in ("positive", "half"):
            for name, d in data[mode]["depth"].items():
                row = dict(method=method, support=mode, band=name)
                for key, stat in (("main", d["main"]), ("fine", d["by_start"]["fine"]),
                                  ("x4f", d["x4"]["fine"]), ("outside", d["outside"])):
                    for label in ("n", "missing", "fail", "capped_mm", "complete_mae_mm"):
                        row[key+"_"+label] = stat[label]
                yield row


def losses(scene, p, mask):
    """独立逐地址重算封顶代价，用于配对计数和检验 R333 输出。"""
    z = p["z"]
    good = (p["alpha"] > 0) & (p["alpha"] <= 1) & (z > 0) & np.isfinite(z)
    e = z-scene.z
    point = np.where(good, np.minimum(abs(e), 1.), 1.)
    edge = mask[:, 4:] & mask[:, :-4]
    diff = abs(e[:, 4:]-e[:, :-4])
    x4 = np.where(good[:, 4:] & good[:, :-4], np.minimum(diff, 1.), 1.)
    return dict(fine=point[mask]*1000., x4f=x4[edge]*1000.)


def compare_losses(scene, predictions, rows):
    main = scene.domains(scene.windows["pooled"])["main"]
    fine = main & scene.fine
    cost = {k: losses(scene, p, fine) for k, p in predictions.items()}
    for row in rows:
        if row["support"] != "positive" or row["band"] != "pooled":
            continue
        for key in ("fine", "x4f"):
            e = cost[row["method"]][key]
            r.need(row[key+"_n"] == len(e) and abs(row[key+"_capped_mm"]-e.mean()) < 1.e-9,
                   "逐地址重算与 R333 不符")
    changes = {}
    for test, control in (("lambda0", "center"), ("lambda03", "center"),
                          ("lambda0", "lambda03"), ("resort", "lambda0")):
        ans = {}
        for key in ("fine", "x4f"):
            delta = cost[test][key]-cost[control][key]
            ans[key] = dict(better=count(delta < 0), tied=count(delta == 0), worse=count(delta > 0),
                            delta_mm=float(delta.mean()), median_delta_mm=float(np.median(delta)))
        changes[test+"_vs_"+control] = ans
    return changes


def decide(rows, correlations, changes, seal):
    r.need(r.code_hash(RECORD/"summary.json") == SUMMARY, "E062 公开汇总变更")
    known = json.loads((RECORD/"summary.json").read_bytes())["cases"]
    old, init = known["adaptive"], known["init"]
    pooled = {q["method"]: q for q in rows if q["band"] == "pooled" and q["support"] == "positive"}
    r.need(all((q["main_n"], q["fine_n"], q["x4f_n"]) == (75660, 50703, 47778)
               for q in pooled.values()), "评价分母变更")
    labels = ("fine_capped_mm", "x4f_capped_mm")
    center_error = {k: abs(pooled["center"][k]-old[k]) for k in labels}
    for comparison in changes.values():
        for key in ("fine", "x4f"):
            term = comparison[key]
            term["sensitive"] = abs(term["delta_mm"]) <= max(.001, center_error[key+"_capped_mm"])
    rho = correlations["pooled"]["main"]["rho"]
    return dict(cpu_vs_archived_abs_mm=center_error,
                reload_check=bool(seal["reload_pass"] and max(center_error.values()) <= .05),
                lambda0_x4_below_center=pooled["lambda0"][labels[1]] < pooled["center"][labels[1]],
                lambda0_x4_below_lambda03=pooled["lambda0"][labels[1]] < pooled["lambda03"][labels[1]],
                init_target_mm={k: init[k] for k in labels},
                above_init={m: {k: pooled[m][k] > init[k] for k in labels}
                            for m in ("lambda0", "lambda03")},
                B_above_A=rho["B"] > rho["A"], C_above_A=rho["C"] > rho["A"])


def run(source, root, output):
    r.need(not output.exists(), "请使用新的评价输出目录")
    seal, pred, aux = validated(source)
    h = {k: seal["predictions"][k] for k in r.LEFT}
    report = evaluation.batch(root, pred, frozen=h)
    r.need(report["checked_external_seal"], "预测未验签")
    rows = list(flatten(report))
    projections = {k: evaluation.prediction(path, h[k]) for k, path in pred.items()}
    scene = evaluation.load_scene(root)
    correlations = ranking(scene, projections["lambda0"], aux)
    changes = compare_losses(scene, projections, rows)
    decision = decide(rows, correlations, changes, seal)
    summary = dict(role=report["role"], numpy=np.__version__, seal=FROZEN, score=r.code_hash(Path(__file__)),
                   r333=report["evaluator_sha256"], inputs=report["input_sha256"], e062_summary=SUMMARY,
                   decision=decision, paired=changes, proxies=correlations,
                   left_main_mae={k: report["methods"][k]["left_fit"]["main"]["conditional_mae"]
                                  for k in r.LEFT})
    output.mkdir(parents=True)
    r.write_json(output/"private333.json", report)
    with (output/"bands.csv").open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary["bands"] = r.code_hash(output/"bands.csv")
    r.write_json(output/"results.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("polar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.batch, args.polar, args.output)
