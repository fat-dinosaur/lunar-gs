"""Read only the three published CSVs. Standard library; no imports from the inverse."""
from collections import Counter, defaultdict
from csv import DictReader
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METHODS = "zero geom endpoint profile dense log aperture raw main".split()


def read(stem):
    with (ROOT/(stem+".csv")).open(encoding="ascii", newline="") as f:
        return list(DictReader(f))


def number(a, b):
    assert isclose(float(a), float(b), rel_tol=1.e-10, abs_tol=1.e-12), (a, b)


def audit():
    rows, table, rank = map(read, ("predictions", "summary", "ranking"))
    assert [len(rows), len(table), len(rank)] == [1544, 458, 32]
    assert Counter(r["scenario"] for r in rows) == {
        "original": 192, "extra": 672, "shallow": 288, "offset": 192, "width": 192, "highfreq": 8}
    keys = set()
    tr = ((2*126+2*78+37*70)/256.)**2  # two reflected rows at each end
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        assert int(r["case"]) == i and int(r["group"]) in range(8)
        key = tuple(r[k] for k in ("group", "scenario", "world", "law", "noise", "gain",
                                   "rotated", "target_m"))
        assert key not in keys
        keys.add(key)
        for k in ("target_m", "score", "fit_mse", "flat_mse", "weight", "eta", "kappa",
                  *(m+"_m" for m in METHODS)):
            r[k] = float(r[k])
            assert isfinite(r[k])
        assert r["kappa"]+1.e-12 >= r["eta"] >= 0. and -1 <= r["raw_m"] <= 3
        assert (1024*r["raw_m"]).is_integer()
        gain = r["flat_mse"]-r["fit_mse"]
        penalty = 2*r["fit_mse"]/(tr-3)
        assert gain >= 0. and penalty >= 0.
        w = gain/(gain+penalty) if gain+penalty > 0 else 0.
        number(w, r["weight"])
        number(w*r["raw_m"], r["main_m"])
        number(sqrt(w*gain), r["score"])
        for k in METHODS:
            r[k+"_ae"] = float(r[k+"_ae"])
            number(abs(r["target_m"]-r[k+"_m"]), r[k+"_ae"])
        sc = r["scenario"]+(str(r["target_m"]) if r["scenario"] == "shallow" else "")
        groups[sc, r["world"]].append(r)
        if r["world"] != "P":
            groups[sc, "MF"].append(r)
    assert len({r["image_sha"] for r in rows}) == 865
    assert len({r["image_sha"] for r in groups["highfreq", "F"]}) == 1
    assert len({r["geometry_sha"] for r in groups["highfreq", "F"]}) == 8
    assert not any(r["edge"] != "False" for r in rows)
    for s in table:
        subset = groups[s["scenario"], s["world"]]
        if s["layer"] == "cell":
            subset = [r for r in subset if s["tag"] == "/".join(
                r[k] for k in ("law", "rotated", "noise", "gain"))]
        elif s["layer"] != "all":
            subset = [r for r in subset if r[s["layer"]] == s["tag"]]
        assert len(subset) == int(s["n"])
        if s["world"] == "P":
            assert sum(r["main_m"] < r["target_m"]/2 for r in subset) == int(s["below_half"])
            assert sum(r["main_m"] > r["target_m"]*1.5 for r in subset) == int(s["above_1p5"])
        number(min(r["score"] for r in subset), s["score_min"])
        number(max(r["score"] for r in subset), s["score_max"])
        for k in METHODS:
            err = [r[k+"_ae"] for r in subset]
            number(mean(err), s[k+"_mae"])
            number(max(err), s[k+"_max"])
        number(max(r["main_ae"] for r in subset), rows[int(s["main_worst"])]["main_ae"])
    flat = groups["original", "MF"]+groups["extra", "MF"]
    for s in rank:
        sc = "original" if s["level"] == "original" else "shallow"+s["level"]
        left = [r["score"] for r in groups[sc, "P"] if r["group"] == s["group"]]
        right = [r["score"] for r in flat if r["group"] == s["group"]]
        number(mean(1 if x > y else .5 if x == y else 0 for x in left for y in right), s["rate"])
        assert str(min(left) > max(right)) == s["win_all"]
        number(min(left), rows[int(s["weakest_p"])]["score"])
        number(max(right), rows[int(s["strongest_flat"])]["score"])
    orig = groups["original", "MF"]
    print("flat peak reduction", 1.-max(r["main_ae"] for r in orig)/max(r["profile_ae"] for r in orig))
    print("main worse than profile on P", sum(r["main_ae"] > r["profile_ae"] for r in groups["original", "P"]))
    peak = max(r["score"] for r in groups["highfreq", "F"])
    for d in (.05, .2, .5):
        sub = groups["shallow"+str(d), "P"]
        print("m, missed half raw/main, negative, worsened vs raw, at/below HF maximum", d,
              *(sum(r[k+"_m"] < .5*d for r in sub) for k in ("raw", "main")),
              sum(r["main_m"] < 0. for r in sub),
              sum(r["main_ae"] > r["raw_ae"] for r in sub),
              sum(r["score"] <= peak for r in sub))
    print("verified predictions, errors, score, breakdowns and rankings")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    audit()
