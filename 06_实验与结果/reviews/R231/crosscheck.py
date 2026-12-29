"""R231 second pass. Check the archive only AFTER the independent proof."""
import csv
from fractions import Fraction as Q
import io
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import integer_check as proof

need, S, T = proof.require, proof.S, 10**8
MODE = {"locked": 3, "dense": 5}
SHA = {
    "R230/enclosure.py": "14e111277eef09ab1a5915c32a6326d5fc35e9a40dc753c241b0922448ef2145",
    "R221/engine.py": "9cdcc0bd79c4db351a019014c929973ba5ba148d39fe86bb9800d257d209875f",
    "R230/bounds.csv": "090fbb2d6cead750254387a409d7a52e2d1d07586de1ebf892958b03265973d1",
    "R230/decisions.csv": "ae96038490d8a7fd37b0a9e25b6784cf4ad195f95c9a4e35d0d10560838dfba7",
    "R230/fits.csv": "9073b447c2c47545533d3c29dddea0e75805ab0a16ccb2679833b0771d487925",
    "R231/integer_bounds.csv": "ff386567ffcd6f1dd8bd0540ee3fff3af6b5d3aca2f04b67201575a9856d3922",
}


def indexed(path):
    rows = {}
    content = proof.source(path, SHA[path])
    for r in csv.DictReader(io.StringIO(content)):
        order = MODE[r["run"]] if "run" in r else int(r["order"])
        key = (order, int(r["j"]), r["material"])
        if "candidate" in r:
            key += (r["phase"], r["candidate"])
        need(key not in rows, "duplicate row")
        rows[key] = r
    return rows


def tables():
    earlier = indexed("R230/bounds.csv")
    decisions = indexed("R230/decisions.csv")
    fits = indexed("R230/fits.csv")
    current = indexed("R231/integer_bounds.csv")
    need(len(earlier) == len(current) == len(decisions) == 72 and len(fits) == 1080, "counts")
    slack = S*T
    unresolved = set()
    margin = {"a": 2*S, "b": 2*S}
    for key, new in current.items():
        old, dec = earlier[key], decisions[key]
        need(dec["choice"] == "reject" and "ratio" in dec["reason"], "decision")
        for ph in proof.SAMPLES:
            scores, low, high = {}, {}, {}
            for f in proof.FACES:
                tag = f"{ph}_{f}_"
                a, b = int(new[tag+"lo"]), int(new[tag+"hi"])
                low[f], high[f] = int(old[tag+"lo"]), int(old[tag+"hi"])
                slack = min(slack, a*T-low[f]*S, high[f]*S-b*T)
                scores[f] = Q(fits[key + (ph, f)]["rms"])
                need(a <= S*scores[f] <= b, "archived fit outside independent bracket")
            need(sorted(scores, key=scores.get)[:2] == ["true", "up4"], "fit order")
            need(dec[ph+"_winner"] == "true" and Q(dec[ph+"_d"]) == Q(4, 5), "winner")
            runner = Q(dec[ph+"_second"])
            need(abs(scores["up4"] - runner) <= Q(1, 10**13), "reported runner")
            need(runner*S <= int(new[ph+"_up4_hi"]), "independent upper bound")
            first = min(low[f] for f in low if f != "true") - high["true"]
            second = min(low[f] for f in ("flat", "down4", "up8")) - high["up4"]
            need(first == int(old[ph+"_first_gap"]) and
                 second == int(old[ph+"_second_gap"]) and min(first, second) > 1, "gaps")
            if ph in margin:
                if 2*low["true"] <= high["up4"]+1:
                    unresolved.add(key + (ph,))
                single = 2*int(new[ph+"_true_lo"])-int(new[ph+"_up4_hi"])-1
                margin[ph] = min(margin[ph], single)
        # Check the pooled upper bound by squaring. No floating sqrt or division.
        L, U = int(old["joint_min_lo"]), int(old["runner_pooled_hi"])
        need(L == min(int(old["j_"+f+"_lo"]) for f in proof.FACES) and L > 0 and U > 0, "pooled lower")
        a, b = (int(old[ph+"_up4_hi"])+1 for ph in "ab")
        need(85*(U-1)**2 <= 49*a*a + 36*b*b <= 85*U*U, "pooled upper")
        ppm = int(old["ratio_lo_ppm"])
        need(2*L > U and L-(U+1)//2 == int(old["excess_lo"]), "pooled excess")
        need(ppm*U <= 10**6*L < (ppm+1)*U and ppm >= 520470, "pooled ratio")
        need(Q(dec["max_ratio"]) >= Q(new["max_ratio_lo"]), "observed ratio")
    need(slack > 0, "not strictly nested")
    need(unresolved == {(n, j, "minus", ph) for n in MODE.values()
                        for j, ph in [(3, "a"), (8, "b")]}, "old phasewise limits")
    need(min(margin.values()) > 0, "independent phase margins")
    print("old single-phase bounds inconclusive", sorted(unresolved), "new margins x 2S", margin)
    print("strictly nested RMS intervals", len(fits), "smallest slack", Q(slack, S*T))
    for mat in proof.MATS:
        vals = [v for v in earlier.values() if v["material"] == mat]
        print(mat, "R230 minimum ratio (ppm), excess (1e-8)",
              min(int(v["ratio_lo_ppm"]) for v in vals), min(int(v["excess_lo"]) for v in vals))


def nodes():
    # These imports are only for a pointwise comparison against the archive.
    for name in ("R230/enclosure.py", "R221/engine.py"):
        proof.source(name, SHA[name])
    sys.path[:0] = [str(HERE.parent / d) for d in ("R230", "R221")]
    import enclosure
    import engine

    indices = {tuple(row): i for i, row in enumerate(proof.ANCHORS)}
    take = [indices[tuple(row)] for row in engine.X]
    need(np.array_equal(engine.X, enclosure.X) and sorted(take) == list(range(85)), "anchors")
    need(proof.SEG == 32, "17 original nodes required")
    shifts = np.zeros((33, 1, 1, 2))
    shifts[:, 0, 0, 0] = np.arange(-16, 17)/20
    for order in MODE.values():
        far, count, diff, radius = 0, 0, 0., 0.
        for j in range(12):
            trial = engine.Trial(j, (1, 3), "big", order)
            authors = dict(enclosure.grids(j, order))
            for f, box, _ in proof.differences(order, j):
                need(box.peak < 2*S, "fixed-point range")
                proof.small(4*S*T)
                for k, mat in enumerate(proof.MATS):
                    lo, hi = box.lo[k][:, take], box.hi[k][:, take]
                    l, p, q, r = trial.anonymous(engine.NAMES.index(f), engine.MATS.index(mat),
                                                  engine.LAWS.index("LS"))
                    # Floating diagnostic. Each binary64 value times S is exact here.
                    rendered = l - np.log(p[:, 1]) - r(shifts) + np.log(q[:, 1])
                    need(np.all((lo <= rendered*S) & (rendered*S <= hi)), "R221 renderer")
                    centers = authors[mat].v[:, enclosure.NAMES.index(f)]
                    diff = max(diff, float(np.max(np.abs(centers-rendered[::2]))))
                    radius = max(radius, authors[mat].r)
                    # Treat R230's rounded proposal as an arbitrary integer array.
                    # Even if the floating proposal was poor the following test
                    # would still have to enclose the exact values.
                    ticks = np.rint(centers*T)
                    need(np.all(np.abs(ticks) < 2*T), "proposal")
                    z = ticks.astype(np.int64)*S
                    e = np.maximum(hi[::2]*T-z, z-lo[::2]*T)
                    far = max(far, int(e.max()))
                    count += z.size
        need(count == 260100 and far <= 100*S, "R230 node budget")
        print(order, "R221 ordinates", count//17*33, "R230 ordinates", count,
              "float delta", diff, "author radius", radius,
              "independent point budget used", far, "/", 100*S)


if __name__ == "__main__":
    proof.verify_constants()
    tables()
    nodes()
