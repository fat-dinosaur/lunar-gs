"""Score sealed full-frame predictions independently from R285 and R286."""
import numpy as np

from scenes import CROP, examples
from storage import ARMS, AUX, BASE, CACHE, HERE, NEW, SIDE, digest, peak, publish, read, signature


def load(suite, seals):
    old = { (int(r["scene"]), r["arm"]): r["sha256"]
            for r in read(HERE.parent / "R285/fingerprints.csv")}
    rows = {int(r["scene"]): r for r in read(HERE / "inputs.csv") if r["suite"] == suite}
    cases = []
    for i, key, images, p, truth, prior in examples(suite):
        row = rows.pop(i)
        assert key == row["input_sha"] and digest(images) == row["image_sha"]
        assert digest(truth["disparity"], truth["visible"], truth["edge"]) == row["truth_sha"]
        with np.load(CACHE / "out" / f"{key}.npz", allow_pickle=False) as output:
            assert sorted(output.files) == sorted(ARMS + AUX)
            data = dict(output)
        seal = seals.pop(key)
        assert seal["output_sha"] == signature(data, ARMS + AUX)
        for arm in ("reverse", "witness"):
            assert seal[f"{arm}_sha"] == digest(data[arm])
        original = ("none", "box2", "gauss2") + NEW + AUX
        assert signature(data, original) == prior
        if suite == "R273":
            assert old.pop((i, "images")) == digest(images)
            for arm in BASE + SIDE:
                assert old.pop((i, arm)) == digest(data[arm])
        assert all(data[a].shape == (56, 104) and np.isin(data[a], np.arange(2., 14.5, .5)).all()
                   for a in ARMS)
        crop = {k: data[k][CROP] for k in ARMS + ("eye",)}
        left, right = truth["visible"]
        crop.update(truth=truth["disparity"][CROP], fb=np.full((48, 68), p[0]*p[1]),
                    left_vis=left[CROP], right_vis=right[CROP], edge=truth["edge"][CROP])
        cases.append(crop)
    assert not rows and (suite == "R286" or not old)
    return {k: np.stack([c[k] for c in cases]) for k in cases[0]}


def masks(case):
    count = case["left_vis"].astype(int) + case["right_vis"]
    return dict(all=np.ones_like(count, bool), one=count == 1, both=count == 2,
                neither=count == 0, edge=case["edge"])


def avg(value):
    return float(value.mean()) if value.size else None


def evaluate(suite, scene, case):
    for area, m in masks(case).items():
        truth, seed, fb = (case[k][m] for k in ("truth", "none", "fb"))
        initial = np.abs(seed-truth)
        correct, bad0 = initial <= .5, initial > 1.
        for arm in ARMS:
            d = case[arm][m]
            error = np.abs(d-truth)
            z = np.abs(fb/d - fb/truth)
            wrong = error > 1
            fixed = int((bad0 & ~wrong).sum())
            lost = int((~bad0 & wrong).sum())
            assert wrong.sum() == bad0.sum() - fixed + lost
            yield dict(suite=suite, scene=scene, area=area, arm=arm, n=len(d),
                       mae_px=avg(error), mae_m=avg(z), bad=wrong.sum(), fixed=fixed, lost=lost,
                       changed=(d != seed).sum(), nearer=(d > seed).sum(),
                       fine_n=correct.sum(), fine_lost=(error[correct] > .5).sum(),
                       fine_bad=wrong[correct].sum(), fine_px=avg(error[correct]), fine_m=avg(z[correct]),
                       within_half=(error <= .5).sum())


def verify_sources(suite, table):
    files = [("R286/fresh_scores.csv", 315)] if suite == "R286" else [
        ("R285/scores.csv", 420), ("R286/trial_scores.csv", 245)]
    for name, count in files:
        old = read(HERE.parent / name)
        assert len(old) == count
        seen = set()
        for ref in old:
            key = ref["scene"], ref["area"], ref["arm"]
            row = table[key]
            n = row["n"]
            vals = dict(row, coverage=1. if n else None, net=row["fixed"] - row["lost"],
                        seed_bad=table[key[0], key[1], "none"]["bad"],
                        fine_mae_px=row["fine_px"], fine_mae_m=row["fine_m"],
                        acc_half=row["within_half"]/n if n else None,
                        acc_one=(n-row["bad"])/n if n else None)
            for k, v in ref.items():
                x = vals[k]
                if isinstance(x, float):
                    assert abs(x - float(v)) <= 5.01e-11, (name, key, k, v, x)
                else:
                    assert ("" if x is None else str(x)) == v, (name, key, k, v, x)
            seen.add(key)
        assert len(seen) == count
        print("verified original rows", name, count)
    if suite == "R286":
        hit = table["pool", "all", "witness"]
        assert (hit["n"], hit["bad"], hit["fixed"], hit["lost"]) == (26112, 2048, 2075, 49)


def gates(suite, table, n):
    def item(arm, area="all", scene="pool"):
        return table[str(scene), area, arm]
    occlusion = [i for i in range(n) if item("none", "one", i)["n"]]
    assert len(occlusion) == n-2
    for arm in ARMS:
        ratio = item(arm, "one")["mae_px"] / item("none", "one")["mae_px"]
        delta = item(arm)["fine_px"] - item("none")["fine_px"]
        bad = int(item(arm)["bad"] - item("none")["bad"])
        wins = sum(item(arm, "one", i)["mae_px"] < item("none", "one", i)["mae_px"]
                   for i in occlusion)
        yield dict(suite=suite, arm=arm, one_ratio=ratio, bad_delta=bad, fine_delta_px=delta,
                   wins=wins, scenes=len(occlusion), passed=int(ratio <= .9 and delta <= .02
                                                              and bad < 0 and wins >= n-3))


def paired(suite, case):
    seed = case["none"]
    initial = seed-case["truth"]
    errors = {a: np.abs(case[a]-case["truth"]) for a in ("reverse", "witness", "guard", "free")}
    r, w, g, f = [errors[k] > 1 for k in ("reverse", "witness", "guard", "free")]
    keep = (np.abs(case["left"]-seed) <= .5) & (np.abs(case["right"]-seed) <= .5)
    assert w[initial < -1].all()
    assert np.array_equal(g, np.where(keep, np.abs(initial) > 1, r))
    assert np.array_equal(w, np.where(case["free"] > seed, np.abs(initial) > 1, f))
    for area, selected in masks(case).items():
        for state, group in (("all", selected), ("fine", np.abs(initial) <= .5),
                             ("middle", (.5 < np.abs(initial)) & (np.abs(initial) <= 1)),
                             ("near", initial > 1), ("far", initial < -1)):
            for agree, active in (("all", selected), ("yes", keep), ("no", ~keep)):
                at = selected & group & active
                def count(mask):
                    return int((at & mask).sum())
                yield dict(suite=suite, area=area, seed=state, agree=agree, n=at.sum(),
                           labels_differ=count(case["reverse"] != case["witness"]),
                           both_good=count(~r & ~w), only_reverse_good=count(~r & w),
                           only_witness_good=count(r & ~w), both_bad=count(r & w),
                           reverse_bad=count(r), witness_bad=count(w),
                           guard_rescues=count(r & ~g), guard_harms=count(~r & g),
                           free_rescues=count(w & ~f), free_harms=count(~w & f),
                           free_rescues_reverse_good=count(~r & w & ~f),
                           guard_rescues_witness_good=count(r & ~w & ~g),
                           reverse_px=avg(errors["reverse"][at]), witness_px=avg(errors["witness"][at]))


def examples_of_disagreement(suite, case):
    truth = case["truth"]
    base = np.abs(case["none"]-truth)
    for label, subset in (("one_bad", masks(case)["one"] & (base > 1)),
                          ("fine", base <= .5)):
        for good, bad in (("reverse", "witness"), ("witness", "reverse")):
            low, high = np.abs(case[good]-truth), np.abs(case[bad]-truth)
            at = subset & (low <= 1) & (high > 1)
            if not at.any():
                continue
            pos = np.unravel_index(np.where(at, high-low, -np.inf).argmax(), at.shape)
            i, v, u = pos
            yield dict(suite=suite, subset=label, good=good, eligible=at.sum(), scene=i, v=v+4, u=u+18,
                       gap_px=high[pos]-low[pos], visible_left=int(case["left_vis"][pos]),
                       visible_right=int(case["right_vis"][pos]), edge=int(case["edge"][pos]),
                       **{k: case[k][pos] for k in ("truth", "none", "reverse", "witness",
                                                    "left", "right", "guard", "panel", "free", "eye")})


def sensitivity(suite, case):
    truth, seed = case["truth"], case["none"]
    for omitted in range(len(truth)):
        use = np.ones_like(seed, bool)
        use[omitted] = False
        one = use & masks(case)["one"]
        start = np.abs(seed-truth)
        fine = use & (start <= .5)
        r, w = (np.abs(case[a]-truth) for a in ("reverse", "witness"))
        yield dict(suite=suite, omitted=omitted, n=use.sum(), n_one=one.sum(), n_fine=fine.sum(),
                   reverse_fine_delta_px=avg((r-start)[fine]), witness_fine_delta_px=avg((w-start)[fine]),
                   reverse_minus_witness_px=avg((r-w)[use]), one_delta_px=avg((r-w)[one]),
                   fine_delta_px=avg((r-w)[fine]), bad_delta=(r[use] > 1).sum()-(w[use] > 1).sum())


def main():
    seals = {s["input_sha"]: s for s in read(HERE / "seals.csv")}
    tables = {k: [] for k in ("scores", "gates", "pairs", "examples", "omit")}
    for suite in ("R273", "R286"):
        case = load(suite, seals)
        n = len(case["truth"])
        assert case["truth"].shape == (n, 48, 68)
        records = []
        for i in range(n):
            records.extend(evaluate(suite, i, {k: a[i] for k, a in case.items()}))
        records.extend(evaluate(suite, "pool", case))
        table = {(str(r["scene"]), r["area"], r["arm"]): r for r in records}
        verify_sources(suite, table)
        tables["scores"].extend(records)
        tables["gates"].extend(gates(suite, table, n))
        tables["pairs"].extend(paired(suite, case))
        tables["examples"].extend(examples_of_disagreement(suite, case))
        tables["omit"].extend(sensitivity(suite, case))
    assert not seals
    for name, rows in tables.items():
        publish(name+".csv", rows)
    for r in tables["gates"]:
        if r["arm"] in ("reverse", "witness", "panel", "guard"):
            print(r)
    peak()


if __name__ == "__main__":
    main()
