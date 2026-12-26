"""R064 post-disclosure review. Only committed E019 public files, no local job."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import (ROOT, C, T, U, METHODS, BRANCH, Fraction as F, gate, geometry, require,
                   infer, generate, ticks, json, np, d4, shapes, template_check)
from offset import verify as offset_test
from collections import Counter
import csv
from hashlib import sha256
from shape_continuum import Block, aggregate, branches
from shape_evidence import solve
from predict19 import pack
from paired_relief import LEVELS

E = ROOT/"06_实验与结果/replication/E019"
D = E/"receipts"
ALL = ("initial", *METHODS)
FLAGS = ("height", "motion", "contrast", "recovered", "actual", "certified", "joint")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fraction(row, which):
    return F(int(row[which+"_num"]), int(row[which+"_den"]))


def read_public():
    manifest = json.loads((D/"manifest.json").read_bytes())
    require(set(manifest["files"]) == {"trials.csv", "groups.csv", "summary.json"}, "public roster")
    for f, h in manifest["files"].items():
        require(digest(D/f) == h, "receipt digest")
    pred = json.loads((E/"prediction.json").read_bytes())
    src = json.loads((E/"input.json").read_bytes())
    reveal = json.loads((E/"reveal.json").read_bytes())
    require(digest(E/"prediction.json") == manifest["prediction_sha256"] == reveal["prediction_sha256"]
            and digest(E/"input.json") == manifest["input_sha256"] and pred["dev"] is False
            and src["job"] == pred["job_sha256"] and src["images"] == pred["image_sha256"]
            and digest(E/"freeze.json") == pred["freeze_sha256"] == src["freeze_sha256"], "public pins")
    with (D/"trials.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (D/"groups.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = list(csv.DictReader(f))
    table = {(int(r["group"]), r["level"], r["method"]): r for r in rows}
    require(len(rows) == len(table) == 2560 and len(groups) == 64, "denominator")
    require(len(pred["predictions"]) == 512 and set(pred["predictions"]) == {r["case"] for r in rows},
            "case inventory")
    require(len(set((r["group"], r["level"], r["case"]) for r in rows)) == 512, "case mismatch")
    return table, groups, pred["predictions"], bytes.fromhex(reveal["seed_hex"])


def recover_ticks(value, n):
    # Check the reported float is the nearest conversion of a 1/256-m sum / n.
    x = float(value)
    ticks = round(x*256*n)
    require(float(F(ticks, 256*n)) == x, "not a lattice total")
    return F(ticks, 256*n)


def review(table, groups):
    summary = json.loads((D/"summary.json").read_bytes())
    counts = {m: Counter() for m in ALL}
    loss = Counter()
    for g, group in enumerate(groups):
        require(int(group["group"]) == g, "ordered groups")
        for level in LEVELS:
            last_cert = F(0)
            for name in ALL:
                row = table[g, level, name]
                dh = recover_ticks(row["height_gain_m"], 1089)
                dc = recover_ticks(row["contrast_gain_m"], 198)
                r = fraction(row, "recovery")
                require(0 <= r <= 1 and row["height_worse"] == row["contrast_worse"] == "0", "damage")
                checks = [dh >= F(1, 50), int(row["moved"]) >= 55, dc >= F(1, 100), r >= F(1, 4)]
                flags = [*checks, all(checks)]
                if name in BRANCH:
                    cert = fraction(row, "cert")
                    require(last_cert <= cert <= r, "certificate order")
                    last_cert = cert
                    # Direction and true amplitude not used in this joint test.
                    flags.extend([cert >= F(1, 4), all(checks[:3]) and cert >= F(1, 4)])
                else:
                    require(not row["cert_num"] and not row["cert_den"], "unexpected certificate")
                    flags.extend([None, None])
                require([row[k] for k in FLAGS] == ["" if v is None else str(int(v)) for v in flags],
                        "incorrect trial threshold")
        for name in ALL:
            for flag in FLAGS:
                key = name+"_"+flag
                values = [table[g, level, name][flag] for level in LEVELS[:4]]
                require(min(values) == group[key], "wrong strong group")
                if group[key]:
                    counts[name][flag] += int(group[key])
        if group["soft_certified"] == "0":
            loss["actual_only" if group["soft_actual"] == "1" else "failed_actual"] += 1
    for m, items in counts.items():
        for flag, value in items.items():
            require(value == summary["counts"][m][flag], "wrong count")
    votes = {}
    for flag in ("actual", "certified", "joint"):
        delta = [int(r["soft_"+flag])-int(r["trend_"+flag]) for r in groups]
        votes[flag] = dict(net=sum(delta), wins=delta.count(1), ties=delta.count(0), losses=delta.count(-1))
    require(votes == summary["soft_minus_trend"], "wrong comparison")
    h1 = counts["soft"]["joint"] >= 48
    h2 = votes["certified"]["net"] >= 8
    require((h1, h2) == (summary["h1"], summary["h2"]), "hypothesis mismatch")
    strong = {}
    for kind, levels in (("a", LEVELS[:2]), ("b", LEVELS[2:4])):
        pool = [r for (_, level, m), r in table.items() if m == "soft" and level in levels]
        strong[kind] = {flag: sum(int(r[flag]) for r in pool) for flag in FLAGS}
    unprotected = {m: sum(int(r["sym_worse"]) for (_, _, name), r in table.items() if m == name)
                   for m in ALL}
    require(all(int(r["moved"]) == 0 for (_, level, _), r in table.items() if level in LEVELS[4:]),
            "unexpected weak/null motion")
    return dict(trials=len(table), votes=counts, failed=loss, soft_minus_trend=votes, h1=h1, h2=h2,
                soft_strong=strong, unprotected_worse=unprotected,
                soft_only_groups=[i for i, r in enumerate(groups)
                                  if r["soft_actual"] == "1" and r["soft_certified"] == "0"])


def ratio(v, key, cap):
    sign, k = key
    return F(sign*int(v[geometry(k)[0]].sum()), int(cap))


def replay(scene, row, pin, bank):
    initial = scene["initial_m"]
    lo, hi, rec = infer(scene["codes"], initial)
    require(sha256(pack(initial, lo, hi, rec)).hexdigest() == pin, "different prediction bytes")
    soft = rec["soft"]
    z, t, a, b = map(ticks, (initial, scene["truth_m"], lo, hi))
    v = ticks(soft.height_m)-z
    true = (-1 if scene["level"].endswith("pit") else 1, C.index(tuple(scene["metadata"]["center_xy"])))
    require(not gate(v, soft.guaranteed_fraction), "unexpected certified joint")
    cap = soft.support.branches
    values = {key: ratio(v, key, value) for key, value in cap.items() if value}
    worst = min(values, key=values.get)
    known = values[true]
    actual = ratio(v, true, int(abs(t-z)[geometry(true[1])[0]].sum()))
    templates = rec["registered"].support.branches
    fixed = min(ratio(v, key, value) for key, value in templates.items())
    require(soft.guaranteed_fraction == fraction(row, "cert") == values[worst] <= known <= actual
            and values[worst] <= fixed <= actual == fraction(row, "recovery"), "gap mismatch")
    blocks = list(branches(z, a, b, "soft"))

    def one(key):
        for block in blocks:
            if block.sign != key[0]:
                continue
            pos = np.flatnonzero(block.centers == key[1])
            if len(pos):
                return Block(key[0], "soft", block.centers[pos], block.lower[pos], block.upper[pos])
        raise ValueError("missing center")

    oracle = solve(z, aggregate([one(true)]), "soft")
    require(oracle.guaranteed_fraction >= known, "conditioning on the true center")
    # A maximizing endpoint is a valid alternative in the relaxed set.
    block = one(worst)
    x, y = C[worst[1]]
    h = np.zeros_like(t)
    h[y-13:y+14, x-13:x+14] = block.upper.reshape(27, 27)
    field = z+worst[0]*h
    require((a <= field) & (field <= b), "alternative outside intervals")
    require(int(h[geometry(worst[1])[0]].sum()) == cap[worst], "unattained maximum")
    require((abs(np.diff(field, axis=1)) <= T//4).all(), "alternative slope")
    local = block.upper.reshape(27, 27)
    rad = np.maximum.reduce(abs(np.indices(local.shape)-13))
    require(h.min() >= 0 and not local[rad == 13].any(), "alternative support")
    for transform in d4(local):
        require(transform-local <= np.clip(36-4*rad, 8, 24)*U, "alternative symmetry")
        step = np.diff(transform[:, 13:], axis=1)
        require((-14*U <= step) & (step <= 4*U), "alternative outward step")
    template_check(z, a, b, rec["registered"], bank)
    adjusted, keys, bad = offset_test(scene, z, a, b, v, rec["registered"])
    require(values[worst] <= adjusted <= actual and (bad["bad_templates"] == 0) == (fixed >= F(1, 4)),
            "camera relaxation inconsistency")
    require(not bad["overlap_exhausted"] or actual >= F(1, 4), "wrong exclusion")
    return dict(group=int(row["group"]), case=row["case"], level=row["level"],
                offset_cap=str(adjusted), possible_offsets=keys,
                **bad,
                centers=len(values), registered_centers=len(templates), actual=int(row["actual"]),
                true_ratio=str(actual), guarantee=str(values[worst]), true_center_cap=str(known),
                known_center_new_action=str(oracle.guaranteed_fraction), template_cap=str(fixed),
                true_is_minimum=known == values[worst], worst_off_height_lattice=bool((h % U).any()))


def report():
    table, groups, pins, seed = read_public()
    result = review(table, groups)
    bank, _ = shapes()
    gap = []
    for g in range(64):
        rows = {level: table[g, level, "soft"] for level in LEVELS[:4]
                if table[g, level, "soft"]["certified"] == "0"}
        if not rows:
            continue
        for w in generate(seed, g):
            if w["level"] in rows:
                r = rows[w["level"]]
                gap.append(replay(w, r, pins[r["case"]], bank))
    require(len(gap) == 38 and all(r["level"].startswith("b_") for r in gap), "gap inventory")
    result["gap"] = gap
    result["diagnoses"] = {}
    for subset, body in (("all", gap), ("actual_pass", [r for r in gap if r["actual"]]),
                         ("actual_fail", [r for r in gap if not r["actual"]])):
        out = dict(n=len(body), single_center=sum(r["centers"] == 1 for r in body),
                   true_is_minimum=sum(r["true_is_minimum"] for r in body),
                   noninteger_extreme=sum(r["worst_off_height_lattice"] for r in body))
        out["no_subquarter_template_after_shift"] = sum(r["bad_after_shift"] == 0 for r in body)
        out["bad_templates"] = sum(r["bad_templates"] for r in body)
        out["bad_after_shift"] = sum(r["bad_after_shift"] for r in body)
        out["no_subquarter_after_overlap"] = sum(r["overlap_exhausted"] for r in body)
        out["pairs_tested"] = sum(r["overlap_tested"] for r in body)
        for tag in ("true_ratio", "true_center_cap", "known_center_new_action", "template_cap", "offset_cap"):
            out[tag] = sum(F(r[tag]) >= F(1, 4) for r in body)
            if subset == "all":
                out[tag+"_groups"] = 64-len({r["group"] for r in body if F(r[tag]) < F(1, 4)})
        result["diagnoses"][subset] = out
    return result


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
