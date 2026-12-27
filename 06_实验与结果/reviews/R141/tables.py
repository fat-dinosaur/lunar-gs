"""R141. Verify the public tables and compute the registered comparisons without pit_inverse."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARC = HERE.parents[1]/"records/E029"
M = "zero corr height_geom height splat_geom splat transport ray_light negative shift".split()
REF = ("zero", "splat", "height")
ZONES = ("mse", "inside", "outside")
ED, EM = 1e-8, 1e-15
alg = "pp pn np nn tie shift".split()
mean = lambda seq: math.fsum(seq)/len(seq)
digest = lambda data: sha256(data).hexdigest()


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def read(name):
    data = (ARC/(name+".csv")).read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode("utf8"))))
    if name in ("A", "B"):
        manifest = json.loads((ARC/(name+".json")).read_text())
        check(manifest["phase"] == name and manifest["rows"] == len(rows)
              and manifest["table_sha256"] == digest(data), name)
        if name == "B":
            check(manifest["prior"] == digest((ARC/"A.csv").read_bytes()), "link")
        title, *lines = data.splitlines(keepends=True)
        check(len(rows) == len(lines), "embedded newline")
        for g in range(8):
            part = [s for s in lines if s.startswith(f"{g},".encode())]
            check(manifest["groups"][str(g)] == {"rows": len(part), "sha256": digest(title+b"".join(part))},
                  "group bytes")
    return rows


def key(r):
    return int(r["group"]), r["law"], int(r["rotate"]), float(r["noise"]), r["world"]


def identity():
    ar, br = read("A"), read("B")
    base = [r for r in ar if r["variant"] == "base"]
    data = {(*key(r), r["method"]): r for r in base}
    test = {(*key(r), r["method"], int(r["b_turn"])): r for r in br}
    cases = list(itertools.product(range(8), ("lambert", "ls"), (0, 1), (0., .002), "PMF"))
    check(len(base) == len(data) == 1536 and len(br) == len(test) == 3840, "unique")
    b_images = defaultdict(set)
    partition = []
    crop, flat = [], []
    for k in cases:
        g, l, turn, noise, world = k
        ar = [data[k+(m,)] for m in M[:8]]
        check(len({r["image_sha"] for r in ar}) == 1 and
              all(r["assumed"] == l and float(r["reg"]) == .001 and r["sub"] == "2" for r in ar),
              "A model")
        if turn and world != "P":
            old = (g, l, 0, noise, world)
            check(data[old+("zero",)]["image_sha"] == ar[0]["image_sha"], "flat A images")
            flat.append(abs(float(data[k+("transport",)]["depth"])-float(data[old+("transport",)]["depth"])))
        for m in M:
            dep = float(data[k+(m if m in M[:8] else "transport",)]["depth"])
            if m == "negative":
                dep = -dep
            r0, r1 = [test[k+(m, u)] for u in (0, 1)]
            fields = "depth corr_crop a_sse a_objective a_active a_out a_normal albedo_sha".split()
            check(all(r0[f] == r1[f] for f in fields), "B-dependence")
            if m == "corr":
                crop.append(abs(dep-float(r0["corr_crop"])))
            for u, r in enumerate([r0, r1]):
                b_images[g, l, noise, world, u].add(r["b_img_sha"])
                check(dep == float(r["depth"]) and (m != "zero" or dep == 0), "proposal")
                check(int(r["unsupported"]) == 0 and float(r["max_share"]) == 0., "coverage")
                check(int(r["a_out"]) == 0 and 0 < int(r["a_active"]) <= 1681 and
                      0 <= float(r["a_normal"]) < 2e-10, "fit")
                err = float(r["mse"]) - (113*float(r["inside"])+328*float(r["outside"]))/441
                partition.append(abs(err))
    check(all(len(v) == 1 for v in b_images.values()) and len(b_images) == 192, "B identities")
    check(max(partition) < 1e-17, "partition")
    report = dict(base=len(base), B_rows=len(br), cases=len(cases),
                  A_images=len({r["image_sha"] for r in base}),
                  B_image_multiplicities=Counter(Counter(r["b_img_sha"] for r in br).values()),
                  B_prediction_multiplicities=Counter(Counter(r["b_pred_sha"] for r in br).values()),
                  partition_max=max(partition), flat_pairs=len(flat), flat_changes=sum(x>ED for x in flat),
                  flat_max_m=max(flat), crop_max_m=max(crop), crop_mean_m=mean(crop),
                  crop_over_cm=sum(x>.01 for x in crop), max_normal=max(float(r["a_normal"]) for r in br),
                  A_nodes=[min(int(r["a_active"]) for r in br), max(int(r["a_active"]) for r in br)])
    return cases, test, report


def contrasts(cases, test):
    # Generate only the eight scalar P depths used for the post-hoc depth error.
    truth = [np.random.Generator(np.random.PCG64([29, g, 1])).uniform(.8, 2.4) for g in range(8)]
    pooled = defaultdict(list)
    flat = []
    for k in cases:
        g, l, turn, sigma, w = k
        target = truth[g] if w == "P" else 0.
        for u, ref, model in itertools.product((0, 1), REF, M):
            if ref == model:
                continue
            p, b = test[k+(model, u)], test[k+(ref, u)]
            depth = float(p["depth"])
            reduction = abs(float(b["depth"])-target) - abs(depth-target)
            gain = [float(b[z])-float(p[z]) for z in ZONES]
            if w != "P" and ref == "zero" and model == "transport":
                flat.append(dict(group=g, law=l, rotate=turn, noise=sigma, world=w, b_turn=u,
                                 depth_m=depth, zero=float(b["mse"]), transport=float(p["mse"]),
                                 gain=gain[0], relative_pct=100*gain[0]/float(b["mse"]),
                                 inner_gain=gain[1], background_gain=gain[2]))
            for mode in (str(u), "both"):
                for z, val in zip(ZONES, gain, strict=True):
                    pooled[w, ref, model, mode, z].append((g, reduction, val))
    delta = {}
    for name, values in pooled.items():
        groups, di, mi = np.array(values).T
        ng = np.bincount(groups.astype(int))
        check(len(ng) == 8 and all(ng == (16 if name[3] == "both" else 8)), "denominator")
        n = len(groups)
        shift = name[2] == "shift"
        d, b = (di>ED).astype(int)-(di < -ED), (mi>EM).astype(int)-(mi < -EM)
        # Count the 3x3 contingency table algebraically; never import the original tag().
        hist = np.bincount(3*d+b+4, minlength=9)
        counts = ([0]*5 + [n] if shift else
                  [int(hist[i]) for i in (8, 6, 2, 0)]+[int(hist[[1,3,4,5,7]].sum()), 0])
        by_g = [float(np.mean(mi[groups==g])) for g in range(8)]
        delta[name] = dict(n=n, **dict(zip(alg, counts, strict=True)),
                           d_improvement_m="" if shift else float(np.mean(di)),
                           mse_improvement=float(np.mean(mi)),
                           mse_positive_groups=sum(x>EM for x in by_g),
                           **{f"g{i}": x for i,x in enumerate(by_g)})
    rows = read("B_contrasts")
    check(len(rows) == len(delta) == 729, "contrast cells")
    max_err = defaultdict(float)
    keys = "world ref method b_turn region".split()
    for row in rows:
        actual = delta[tuple(row[k] for k in keys)]
        check(set(row) == set(keys) | set(actual), "contrast columns")
        for col, v in actual.items():
            if isinstance(v, float):
                gap = abs(v-float(row[col]))
                check(math.isclose(v, float(row[col]), abs_tol=1e-17, rel_tol=1e-12), (row,col,gap))
                max_err[col] = max(max_err[col], gap)
            else:
                check(row[col] == str(v), (row,col,v))
    check(len({tuple(r[k] for k in keys) for r in rows}) == len(delta), "unique contrasts")
    return delta, flat, dict(rows=len(rows), max_mean_errors=dict(max_err))


def flat_effects(flat):
    result = {}
    for w, u in itertools.product(("M", "F", "both"), (0, 1, "both")):
        rows = [r for r in flat if w in ("both", r["world"]) and u in ("both", r["b_turn"])]
        up = [r for r in rows if abs(r["depth_m"])>ED and r["gain"]>EM]
        d = [r["depth_m"] for r in up]
        pos = [v for v in d if v>ED]
        result[f"{w}_{u}"] = dict(n=len(rows), up=len(up), positive=len(pos),
            max_positive_m=max(pos, default=None), above_cm=sum(abs(v)>.01 for v in d),
            min_m=min(d), both_zones=sum(min(r["inner_gain"], r["background_gain"])>EM for r in up),
            max_pct=max(r["relative_pct"] for r in up),
            median_pct=float(np.median([r["relative_pct"] for r in up])),
            n_clean=sum(r["noise"] == 0 for r in up),
            max_clean_m=max(abs(r["depth_m"]) for r in up if r["noise"] == 0),
            group_counts=[sum(r["group"]==g for r in up) for g in range(8)],
            distinct_A_cases=len({tuple(r[f] for f in ("group","law","rotate","noise","world")) for r in up}))
    return result


if __name__ == "__main__":
    cases, test, report = identity()
    delta, flat, compare = contrasts(cases, test)
    print(json.dumps(dict(identity=report, contrasts=compare, flat=flat_effects(flat)),
                     sort_keys=True, indent=2))
