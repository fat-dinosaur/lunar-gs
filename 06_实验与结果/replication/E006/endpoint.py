"""Post hoc numerical sensitivity analysis. Never changes the primary experiment."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/src"))
from lunargs import cohort, score_cohort as score
from lunargs.records import config, read_json, write_json, close_tree, RECORDS, verify_record, digest


def simulation(bundle_root):
    cfg = config("E006")
    version = RECORDS/cfg["id"]
    m = verify_record(version)
    locked = read_json(version/"sealed.json")
    if digest(version/"sealed.json") != m["run"]["registry"]:
        raise ValueError("wrong registry")
    counts = {k:Counter() for k in cfg["methods"]}
    worst = {k:0. for k in counts}
    centers = {k:0. for k in counts}
    trial, raw = [], []
    bound = 3.
    ulp = float(np.spacing(np.float32(bound)))
    for job in cohort.plan(cfg, "evaluation"):
        p = bundle_root/(job.key+".npz")
        info, fields, _ = cohort.checked(p, job, locked["signature"], cfg)
        if info != locked["bundles"][job.key]:
            raise ValueError("corrupt input")
        with np.load(p, allow_pickle=False) as arrays:
            for k in counts:
                name = "centers_"+k
                if name in arrays:
                    values = arrays[name]
                    if not np.isfinite(values).all():
                        raise ValueError("nonfinite center")
                    centers[k] = max(centers[k], float(np.max(abs(values))))
        raw.extend(score.scan(cfg, job, fields))
        for k in counts:
            a = fields[k].copy()
            x = a[:, 8:-8, 8:-8]
            delta = np.abs(x.astype(float))-bound
            excess = np.isfinite(x) & (delta > 0)
            correct = excess & (delta <= ulp)
            counts[k].update(nonfinite=int(np.count_nonzero(~np.isfinite(x))),
                             outside=int(excess.sum()), beyond_one=int((excess & ~correct).sum()),
                             corrected=int(correct.sum()), affected_images=int(correct.any((1, 2)).sum()))
            worst[k] = max(worst[k], float(delta[excess].max(initial=0.)))
            x[correct] = np.copysign(bound, x[correct])
            fields[k] = a
        trial.extend(score.scan(cfg, job, fields))
    original = score.summarize(cfg, raw, "evaluation")
    close_tree(original, read_json(version/"summary.json"), atol=1.e-12, rtol=1.e-12)
    clipped = score.summarize(cfg, trial, "evaluation")
    def compact(s):
        return dict(passed_all=s["passed_all"], complete={k:v["complete"] for k,v in s["methods"].items()},
                    comparisons={k:{a:v[a] for a in ("complete","wins","p","adjusted_p","R_change_m")}
                                 for k,v in s["comparisons"].items()})
    return dict(type="post-hoc one-ULP sensitivity at +/- 3 m", bound_m=bound, one_ulp_m=ulp,
                interior=counts, worst_excess_m=worst,
                observed_center_max_abs_m={k:v for k,v in centers.items() if v > 0},
                frozen=compact(original), clipped=compact(clipped))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundles",type=Path)
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    result = simulation(a.bundles)
    if a.write:
        write_json(HERE/"endpoint.json", result)
    else:
        close_tree(read_json(HERE/"endpoint.json"), result, atol=1.e-12, rtol=1.e-12)
    print(result["interior"])
    for name, q in result["clipped"]["comparisons"].items():
        print(name, q["complete"], q["wins"], q["R_change_m"]["mean"])
