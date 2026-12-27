"""Independent scoring of the public artificial E037 prediction ledger. No author imports."""
import csv
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "05_算法代码/shape_truth"
NAMES = ("flat", "tilt", "wideG+", "wideG-", "wideP+", "wideP-",
         "narrowG+", "narrowG-", "narrowP+", "narrowP-", "scarp", "waves")
MODES = ("base", "shift", "shear", "bend", "weak")
COEF = [0, -2, 2, -4, 4]
PAIRS = ["TF", "GT", "PT", "GP"]
BUDGET = dict(F=41, T=1025, G=5125, P=5125)
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
POINTS = np.array([(x, y) for axis in AXES for y in axis for x in axis])/64.
GRID = np.array(np.meshgrid(*([np.arange(-63, 64, 2)/64.]*2))).reshape(2, -1).T
DESIGN = np.c_[np.ones(4096), GRID]
QR = np.linalg.qr(DESIGN)[0]


def check(flag, msg):
    if not np.all(flag):
        raise ValueError(msg)


def load(file):
    with (SRC/file).open(encoding="ascii", newline="") as handle:
        return list(csv.DictReader(handle))


def decode(idx):
    check(0 <= idx < 9225, "bad ID")
    block, h = divmod(idx, 41)
    slope, r = divmod(block, 9)
    i, j = divmod(slope, 5)
    return (h/2.-10., COEF[i], COEF[j], COEF[(r+1)//2],
            "-" if r == 0 else ("G" if r % 2 else "P"))


def allowed(idx, family):
    h, a, b, d, radial = decode(idx)
    return radial == family or (d == 0 and (family != "F" or a == b == 0))


def fields(kind, xy):
    x, y = xy.T
    rr = np.sum(xy**2, axis=1)
    if kind == "G":
        return np.exp(-2.*rr)
    if kind == "P":
        return np.clip(1.-rr, 0., None)**2
    return 0.


@cache
def target(name, width):
    def values(xy):
        xy = xy*(width/128.)
        x, y = xy.T
        if name == "flat":
            return np.zeros(len(x))
        if name == "tilt":
            return 4.*(x-y)
        if name == "scarp":
            return 1.8*np.tanh((.8*x+.6*y)/.18-1.)
        if name == "waves":
            phase = np.pi*(xy @ np.array([[1.35, -.85], [.69, 1.9]]))+[.4, -.7]
            return np.sin(phase) @ [1.6, 1.1]+xy @ [.5, .2]
        wide = name.startswith("wide")
        return ((2.*(x-y) if wide else 0.) + (4. if name.endswith("+") else -4.) *
                fields(name[-2], xy if wide else 2.*xy))
    return values(GRID), values(POINTS)


@cache
def model(block):
    _, a, b, d, kind = decode(41*block)
    def values(xy):
        return xy @ [a, b]+d*fields(kind, xy)
    return values(GRID), np.round(8.*values(POINTS))/8.


@cache
def metrics(name, width, block):
    truth, tq = target(name, width)
    pred, pq = model(block)
    e = pred-truth
    residual = e-QR @ (QR.T @ e)
    tilt = np.linalg.norm(QR[:, 1:].T @ e)/64.
    r = truth-QR @ (QR.T @ truth)
    rel = np.std(e)
    rem = np.linalg.norm(residual)/64.
    check(abs(rel**2-rem**2-tilt**2) < 1.e-11, "affine decomposition")
    return dict(relative=rel, shape=rem, tilt=tilt, anchors=np.std(pq-tq),
                gain=None if name in ("flat", "tilt") else float(pred @ r/(r @ r)),
                bias=e.mean(), center=pq[24]-tq[24])


def score_row(row):
    fam, name, width = row["family"], row["terrain"], int(row["width"])
    ids, values, estimates = [], [], []
    for phase in ("7", "6"):
        cid, count, ties = (int(row[key+phase]) for key in ("id", "count", "ties"))
        train, val = (float(row[k+phase]) if row[k+phase] else None for k in ("train", "verify"))
        check(0 <= ties <= count <= BUDGET[fam], "eligibility")
        if cid == -1:
            check(count == 0 and train is None and val is None, "missing")
        else:
            check(allowed(cid, fam) and ties and train is not None, "selection")
            z = metrics(name, width, cid//41).copy()
            h = decode(cid)[0]
            offset = h-(int(row["g"]) % 5-2)/2.
            z.update(bias=z["bias"]+offset, center=z["center"]+offset)
            estimates.append(z)
        ids.append(cid)
        values += [train, val]
    wrong = np.array([float(row["wrong"+str(j)]) for j in range(1, 8)])
    check(all(abs(t) <= 1.+1.e-12 for t in [*values, *wrong] if t is not None), "score range")
    complete = None not in values
    gap, error = None, {}
    if len(estimates) == 2:
        heights = [decode(i)[0]+model(i//41)[1] for i in ids]
        gap = np.max(abs(heights[1]-heights[0]))
        for field in estimates[0]:
            error[field] = np.array([v[field] for v in estimates])
    return dict(s=min(t if t is not None else -1. for t in values[1::2]), valid=complete,
                verify=np.array(values[1::2]), win=bool(complete and min(values) >= .96 and gap <= 4.),
                ids=ids, gap=gap, error=error, wrong=wrong)


def records():
    table = load("predictions.csv")
    check(len(table) == 7200, "total")
    out = {}
    for row, idx in zip(table, product(range(15), NAMES, MODES, (128, 64), BUDGET), strict=True):
        key = (int(row["g"]), row["terrain"], row["condition"], int(row["width"]), row["family"])
        check(key == idx, "duplicate, reordered or missing row")
        out.setdefault(key[:-1], {})[key[-1]] = score_row(row)
    return out


def contrast(idx, pair, code):
    a, b = (pair[k] for k in code)
    both = a["valid"] and b["valid"]
    delta = a["s"]-b["s"]
    wrong = a["wrong"]-b["wrong"]
    out = dict(idx=idx, ds=delta, wrong=wrong, valid=both, witness=a["win"],
               joint=a["win"] and b["win"], equal=a["gap"] == 0 and b["gap"] == 0,
               stronger=both and min(a["verify"]-b["verify"]) > 1.e-6,
               beats=delta > max(wrong), complete=bool(a["error"] and b["error"]))
    if out["complete"]:
        for k in ("relative", "shape", "tilt", "bias", "anchors"):
            x, y = (np.abs(r["error"][k]) for r in (a, b))
            out[k] = max(x)-max(y)
            out[k+"2"] = x-y
    return out


def average(v):
    return float(np.mean(v)) if len(v) else None


def count(items):
    usable = [t for t in items if t["complete"]]
    valid = [t["ds"] for t in items if t["valid"]]
    gain = [t for t in usable if t["ds"] > 1.e-6]
    bad = [t for t in gain if min(t["relative2"]) > .01]
    agree = sum(max(t["relative2"]) < -.01 for t in gain)
    wrong = np.mean([t["wrong"] for t in items], axis=0)
    stats = dict(n=len(items), valid=len(valid), estimated=len(usable), gains=len(gain),
                 counter=len(bad), agree=int(agree), mixed=int(len(gain)-len(bad)-agree),
                 scored_counter=sum(t["valid"] for t in bad),
                 witness_counter=sum(t["witness"] for t in bad),
                 both_witness_counter=sum(t["joint"] for t in bad),
                 shape_counter=int(sum(min(t["shape2"]) > .01 for t in gain)),
                 shape_agree=int(sum(max(t["shape2"]) < -.01 for t in gain)),
                 wrong_max=float(max(wrong)), ds=average([t["ds"] for t in items]),
                 valid_ds=average(valid), strict_win=int(sum(t["ds"] > 0 for t in items)))
    for k in ("relative", "shape", "tilt", "bias", "anchors"):
        stats["d_"+k] = average([t[k] for t in usable])
    if len(items) == 15:
        # A >1e-10 margin avoids giving a geometry vote for round-off.
        stats["score_pass"] = int(bool(valid) and stats["ds"] > max(0., max(wrong))
                                  and stats["valid_ds"] > 0 and stats["strict_win"] >= 9)
        stats["terrain_pass"] = int(len(usable) == 15 and stats["d_relative"] < -1.e-10
                                    and sum(t["relative"] < -1.e-10 for t in usable) >= 9)
        for j, d in enumerate(wrong):
            stats[f"d_wrong{j+1}"] = float(d)
    return stats, bad


def compare(stats, expected, key):
    for name, val in stats.items():
        ref = expected[name]
        if val is None:
            check(ref in (None, ""), (key, name, ref, val))
        else:
            check(abs(float(ref)-val) < 1.e-9*(1.+abs(val)), (key, name, ref, val))


def run():
    table = records()
    totals = json.loads((SRC/"summary.json").read_text(encoding="ascii"))
    examples = json.loads((SRC/"counterexamples.json").read_text(encoding="ascii"))
    layers = {(int(x["width"]), x["terrain"], x["condition"], x["comparison"]): x
              for x in load("layers.csv")}
    models = {(int(x["width"]), x["terrain"], x["condition"], x["family"]): x
              for x in load("models.csv")}
    floors = {(int(x["width"]), x["terrain"], x["condition"], x["family"]): x
              for x in load("floor.csv")}
    check(len(layers) == len(models) == len(floors) == 480, "layer count")
    output, audit = {}, {}
    tied, unstable = [], []
    for width, fam in product((128, 64), BUDGET):
        allfits = []
        for terrain, condition in product(NAMES, MODES):
            key = width, terrain, condition, fam
            rows = [table[g, terrain, condition, width][fam] for g in range(15)]
            low = min(metrics(terrain, width, j)["relative"] for j in range(225) if allowed(41*j, fam))
            fits = [r["error"] for r in rows if r["error"]]
            allfits.extend(fits)
            errs = [max(z["relative"]) for z in fits]
            compare(dict(n=15, complete=sum(r["valid"] for r in rows), estimable=len(fits),
                         witness=sum(r["win"] for r in rows), score=average([r["s"] for r in rows]),
                         **{v: average([max(abs(e[v])) for e in fits])
                            for v in ("relative", "shape", "tilt", "anchors", "bias", "center")}),
                    models[key], key)
            compare(dict(floor_m=low, denominator=len(fits), observed_m=average(errs),
                         optimal_to_nm=sum(x <= low+1.e-9 for x in errs)), floors[key], key)
        gains = [v for z in allfits for v in z["gain"] if v is not None]
        compare(dict(nonplanar_directions=len(gains), lost=sum(abs(v) <= 1.e-10 for v in gains),
                     reverse=sum(v < -1.e-10 for v in gains)), totals[str(width)][fam], fam)
    for width, pair in product((128, 64), PAIRS):
        name = f"{width}/{pair}"
        cases = [contrast(ix, data, pair) for ix, data in table.items() if ix[-1] == width]
        stats, bad = count(cases)
        passed = joint = 0
        for terrain, condition in product(NAMES, MODES):
            key = (width, terrain, condition, pair)
            subset = [t for t in cases if t["idx"][1:3] == (terrain, condition)]
            s, _ = count(subset)
            compare(s, layers[key], key)
            passed += s["score_pass"]
            joint += s["score_pass"]*s["terrain_pass"]
            if sum(t["relative"] < -1.e-10 for t in subset if t["complete"]) != int(layers[key]["improve_relative"]):
                unstable.append(key)
            if key == (64, "flat", "bend", "GT"):
                audit["fixed_layer"] = s
        stats.update(passes=passed, both_pass=joint)
        compare(stats, totals[str(width)][pair], name)
        for kind in ("first", "worst"):
            saved = examples[name][kind]
            a = saved["candidate"]
            ix = a["g"], a["terrain"], a["condition"], a["width"]
            possible = [t for t in bad if max(min(q["relative2"]) for q in bad)
                        - min(t["relative2"]) <= 1.e-10] if kind == "worst" else bad[:1]
            check(ix in [q["idx"] for q in possible], (name, kind, "example"))
            if len(possible) > 1:
                tied.append([name, len(possible)])
            for family, reported in zip(pair, (a, saved["baseline"])):
                check(table[ix][family]["ids"] == reported["ids"], (ix, family))
            t = next(t for t in bad if t["idx"] == ix)
            check(max(abs(t["relative2"]-saved["change"]["relative_both"])) < 1.e-10, ix)
        stronger = [t for t in bad if t["stronger"]]
        strict = [t for t in stronger if t["joint"] and t["equal"] and t["beats"]]
        per_case = [t for t in stronger if t["beats"] and t["witness"]
                    and table[t["idx"]][pair[0]]["gap"] == 0.]
        stats.update(joint_beats=sum(bool(t["joint"] and t["beats"]) for t in bad),
                     joint_beats_stronger=sum(bool(t["joint"] and t["beats"]) for t in stronger),
                     verify_both=len(stronger), verify_both_witness=sum(t["joint"] for t in stronger),
                     same_new_beats=len(per_case), same_new_beats_both_witness=sum(t["joint"] for t in per_case),
                     all_strict=len(strict), first_all_strict=strict[0]["idx"] if strict else None)
        output[name] = stats
    audit["worst_ties_within_1e-10_m"] = tied
    audit["layers_with_win_count_change_at_1e-10_m"] = unstable
    audit["comparisons"] = output
    audit["prediction_sha256_lf"] = sha256((SRC/"predictions.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return audit


def save_or_check(name, result):
    import sys
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    path = HERE/name
    if sys.argv[1:] == ["--record"]:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        check(path.read_text(encoding="utf-8") == text, name)
    print(name, "OK")


if __name__ == "__main__":
    save_or_check("recount.json", run())
