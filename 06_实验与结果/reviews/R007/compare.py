"""R007 phase B: compare the frozen independent calculation to E003 exports.

No author scoring or training code called. Supplementary controls are exploratory.
"""
import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

from blind import (CORE, HERE, PROT, TERRAIN, W, SCORES, aggregate, blob, check, coordinates,
                   dump, read_inputs, score, sha, triplet)
from rebuild import fingerprint

F = dict(loss_m="PM", pit_m="P", mimic_m="M", flat_m="F", paint_m="MF")


class Compare:
    def __init__(self):
        self.n = 0
        self.n_numeric = 0
        self.max_diff = 0.
        self.largest = ""

    def item(self, actual, expected, label, tol):
        self.n += 1
        if expected is None:
            check(actual in (None, ""), label)
        elif isinstance(expected, (str, bool)):
            check(actual == expected, label)
        else:
            self.n_numeric += 1
            delta = abs(float(actual)-float(expected))
            check(delta <= tol, f"{label} {actual} vs {expected}")
            if delta > self.max_diff:
                self.max_diff, self.largest = delta, label


def trials(cache, text, own, pairs):
    stats = Compare()
    raw = list(csv.DictReader(StringIO(text.decode("utf-8-sig"))))
    cfg = json.loads(blob(PROT+".json"))
    _, _, maps, _ = read_inputs(cache, cfg)
    check(len({r["case"] for r in raw}) == len(raw) == len(own)+len(pairs), "table size")
    seen, n_failed, masks, img, digests = set(), 0, set(), {}, {}
    for path in cache.glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            img[path.stem] = str(archive["image"])
            for k in cfg["methods"]:
                digests[path.stem, k] = str(archive["digest_"+k])
    for row in raw:
        c, s, d = row["condition"], int(row["texture"]), int(row["diameter_m"])
        w, m, b = row["kind"], row["method"], row["baseline"]
        prefix = f"{c}_{s}_{d}"
        support = np.zeros((64, 64), bool)
        stats.item(row["status"], "ok", row["case"], 0)
        n_failed += int(row["status"] != "ok")
        if w == "pair":
            key = c, s, d, b, m
            tag = prefix+"_vs_"+b+"_"+m
            rec = pairs[key]
            support[CORE] = np.isfinite([maps[prefix+"_"+world, k] for world in W for k in (b, m)]).all(0)
            data = {field: -rec["gain"][name] for field, name in F.items()}
            data.update(base_loss_m=rec["before"]["PM"], candidate_loss_m=rec["after"]["PM"],
                        truth_m=None, depth_m=None, mae_m=None, bias_m=None,
                        image_digest=None, height_digest=None)
        else:
            key = c, s, d, m, w
            name = prefix+"_"+w
            tag = name+"_"+m
            rec = own[key]
            support[CORE] = np.isfinite(maps[name, m])
            data = dict.fromkeys([*F, "base_loss_m", "candidate_loss_m"])
            data.update(truth_m=rec["truth"], depth_m=rec["D"], mae_m=rec["mae"], bias_m=rec["bias"],
                        image_digest=img[name], height_digest=digests[name, m], baseline=None)
        check(key not in seen and row["case"] == tag, tag)
        seen.add(key)
        totals = own[c, s, d, m, "P"]
        masks.add(fingerprint(support))
        data.update(n=rec["n"], n_rim=rec["rim"], n_floor=rec["floor"], total_rim=totals["rim_total"],
                    total_floor=totals["floor_total"], support_digest=fingerprint(support),
                    coverage=rec["n"]/2304)
        for k, val in data.items():
            stats.item(row[k], val, tag+"/"+k, 1e-10)
    check(seen == set(own) | set(pairs), "table keys")
    return dict(n_rows=len(raw), failed=n_failed, unique_support_hashes=len(masks), **vars(stats))


def summary(text, sealed, pairs):
    stats = Compare()
    data = json.loads(text)
    cfg = json.loads(blob(PROT+".json"))
    pr = sealed["primary"]
    decision = dict(planned=32, complete=pr["complete"], wins=pr["success"], rate=pr["success"]/32,
                    passed=bool(pr["passed"]), p_one_sided=pr["p_upper"], low_one_sided=0.)
    stats.item(data["split"], "evaluation", "split", 0)
    stats.item(data["n_inputs"], 384, "n_inputs", 0)
    stats.item(data["n_rows"], len(pairs)+sealed["n_own"], "n_rows", 0)
    for k, expected in decision.items():
        stats.item(data["decision"][k], expected, "decision/"+k, 1e-12)
    rng = np.random.default_rng(cfg["primary"]["bootstrap_seed"])
    for setting in cfg["conditions"]:
        c = setting["key"]
        local = sealed["groups"][c if c == "main" else c+"_12"]
        other = data["conditions"][c]
        n = setting["seed_count"]
        stats.item(other["seeds"], n, c, 0)
        for m in cfg["methods"]:
            for w in W:
                target = local["own"][m][w]
                for field, k in (("coverage", "coverage"), ("mae_m", "mae"), ("bias_m", "bias"),
                                 ("depth_ae_m", "abs_e"), ("depth_m", "D"), ("truth_m", "truth"),
                                 ("measured", "n_depth"), ("n", None)):
                    value = target[k] if k else local["n"]
                    stats.item(other["methods"][m][w][field], value, f"{c}/{m}/{w}/{field}", 1e-12)
        rng = np.random.default_rng(cfg["primary"]["bootstrap_seed"])
        resamples = rng.choice(n, size=(20000, n))
        for i, j in cfg["checks"]:
            t = other["pairs"][i+"_to_"+j]
            stats.item(t["planned"], n, "plan", 0)
            stats.item(t["complete"], n, "complete", 0)
            check(t["dropped"] == [], "incomplete")
            rec = local["pairs"][i+"->"+j]
            stats.item(t["base_loss_m"], rec["before"]["PM"], c+"/"+i+"/base", 1e-12)
            stats.item(t["candidate_loss_m"], rec["after"]["PM"], c+"/"+i+"/candidate", 1e-12)
            for f, k in F.items():
                blocks = [-np.mean([pairs[c, 913001+97*b, d, i, j]["gain"][k] for d in setting["diameters"]])
                          for b in range(n)]
                low, high = np.percentile(np.take(blocks, resamples).mean(axis=1), [2.5, 97.5])
                for col, expected in dict(n=n, mean=np.mean(blocks), low=low, high=high).items():
                    stats.item(t["change"][f][col], expected, f"{c}/{i}/{j}/{f}/{col}", 1e-12)
    return dict(n_intervals=len(cfg["checks"])*len(cfg["conditions"])*len(F), **vars(stats))


def controls(cache, sealed, own, pairs):
    """Post hoc, same input, no tuning. A truth-only ceiling is not an estimator."""
    cfg = json.loads(blob(PROT+".json"))
    ids = [913001+97*i for i in range(32)]
    names = ["zero", "init", "init_mean", "centers", "refined", "robust"]
    pool = {k: [] for k in [*names, "blur1", "blur2", "median3"]}
    counts = []
    for seed in ids:
        for d in (8, 12):
            h = {k: [] for k in pool}
            for world in W:
                with np.load(cache/f"main_{seed}_{d}_{world}.npz", allow_pickle=False) as f:
                    for k in names:
                        h[k].append(f[k][CORE].astype(float))
                    a = f["init_mean"].astype(float)
                    for sigma in (1, 2):
                        h["blur"+str(sigma)].append(gaussian_filter(a, sigma)[CORE])
                    h["median3"].append(median_filter(a, size=3)[CORE])
            ref, masks = coordinates(seed, d)
            floor = masks[1]
            counts.append([masks[0].sum(), floor.sum()])
            true_signal = ref[0]-ref[1]
            for k in pool:
                data = np.array(h[k])
                check(np.isfinite(data).all(), "control comparison needs shared support")
                r = triplet(data, ref, masks, np.ones_like(floor, bool))
                # Diagnostic only: projection of the P-M difference map onto known pit.
                r.update(amplitude=np.sum((data[0]-data[1])*true_signal)/np.sum(true_signal**2),
                         world_P_mae=abs(data[0]-ref[0]).mean(),
                         floor_P_mae=abs(data[0]-ref[0])[floor].mean())
                pool[k].append(r)

    losses = lambda m, k: np.array([r[k] for r in pool[m]]).reshape(32, 2).mean(axis=1)
    info = {}
    for k, rows in pool.items():
        scores = [*SCORES, "world_P_mae", "floor_P_mae", "amplitude", "response_PM"]
        info[k] = aggregate(rows, scores)
        info[k]["lower_PM_than_refined_blocks"] = np.sum(losses(k, "PM") < losses("refined", "PM"))
        info[k]["lower_area_than_refined_blocks"] = np.sum(
            losses(k, "area_mae") < losses("refined", "area_mae"))
    limit = cfg["primary"]["required_mean_gain_m"]
    needed = sealed["primary"]["needed"]
    interaction = (losses("refined", "PM")-losses("centers", "PM")
                   -losses("init_mean", "PM")+losses("init", "PM"))
    def power(p):
        return sum(math.comb(32, k)*p**k*(1-p)**(32-k) for k in range(needed, 33))

    # Match the 16 pressure cases. Measure baseline on the identical subset.
    reference16 = {}
    for method in ("init_mean", "refined", "robust"):
        j = ("init_mean", "refined") if method != "robust" else ("robust", "refined")
        role = "after" if method == "refined" else "before"
        rows = [pairs["main", s, 12, *j][role] for s in ids[:16]]
        reference16[method] = aggregate(rows, [*SCORES, "eP", "eM", "eF"])
    cancellation = {}
    for name in ("main", "weak", "quiet", "light", "shift"):
        rows = [(own[name, s, 12, "refined", "P"]["e"], own[name, s, 12, "refined", "M"]["e"])
                for s in ids[:16]]
        p, m = np.transpose(rows)
        # "Joint > 0.5" is a descriptive cut for diagnosing shared bias, not a new outcome.
        cancellation[name] = dict(same_sign=np.sum(p*m > 0), both_above_half_m=np.sum((p > .5) & (m > .5)),
                                  mean_joint_error=(p+m).mean()/2, pm=np.mean(abs(p-m)),
                                  pm_identity=np.mean(abs(p)+abs(m)-abs(p-m)))
    return dict(main=info, min_rim_floor=np.min(counts, axis=0), max_rim_floor=np.max(counts, axis=0),
                pm_interaction_m=interaction.mean(), reference16=reference16, shared_bias_16=cancellation,
                achievable_if_perfect=int(np.sum(losses("init_mean", "PM") >= limit)),
                nearest_PM_gain_m=max(r["gain"]["PM"] for r in sealed["primary"]["blocks"]),
                n_positive_PM_cases=np.sum(np.array([r["PM"] for r in pool["refined"]])
                                          < np.array([r["PM"] for r in pool["init_mean"]])),
                exact_rejection_probability={str(p): power(p) for p in (.5, .6, .7, .8)})


def main(cache):
    sealed, own, pairs = score(cache)
    check(dump(sealed, True) == (HERE/"sealed.json").read_text("utf8").strip(), "sealed results changed")
    csvdata = (cache.parent/"trials.csv").read_bytes()
    summarydata = (cache.parent/"summary.json").read_bytes()
    files = {"trials.csv": sha(csvdata), "summary.json": sha(summarydata),
             "sealed.json": sha((HERE/"sealed.json").read_bytes())}
    for name in ("score_challenge.py", "challenge.py"):
        files[name] = sha(blob(TERRAIN.replace("terrain.py", name)))
    return dict(hashes=files, table=trials(cache, csvdata, own, pairs),
                summary=summary(summarydata, sealed, pairs), exploratory=controls(cache, sealed, own, pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = dump(main(args.cache), pretty=True)
    if args.check:
        check(result == (HERE/"comparison.json").read_text("utf8").strip(), "comparison changed")
        print("R007 phase B comparison verified")
    else:
        print(result)
