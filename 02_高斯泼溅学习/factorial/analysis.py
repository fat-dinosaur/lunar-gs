"""Fixed contrasts computed within mother terrain. The two matrices overlap."""
import csv
import itertools
import json
from pathlib import Path

from experiment import (ARMS, BLOCKS, FIELDS, HERE, SEEDS, STEPS, WORLDS,
                        check, digest, np, write)

KEYS = ("L", "J", "P", "M", "F", "paint", "MAE", "mae_P", "mae_M", "mae_F", "B")
DEFAULT = (1, 0, 1, 1, 1)
MAIN = tuple(itertools.product((0, 1), repeat=3))


def read(seed):
    with (HERE/f"cells{seed}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(BLOCKS)*len(ARMS)*len(STEPS)
    values, rms = {}, {}
    for i, block in enumerate(BLOCKS):
        n = len(ARMS)*len(STEPS)
        chunk = rows[n*i:n*(i+1)]
        for k in ("inputs", "starts", "truth_P", "truth_M", "truth_F"):
            assert len({r[k] for r in chunk}) == 1
        for r, (arm, step) in zip(chunk, itertools.product(ARMS, STEPS), strict=True):
            assert (int(r["seed"]), int(r["angle"]), int(r["diameter_m"]), int(r["changed"])) == (
                seed, *block)
            assert (r["renderer"], *(int(r[k]) for k in FIELDS[1:])) == arm
            assert int(r["step"]) == step and r["truth_M"] == r["truth_F"]
            assert all(float(r[k]) == 1 for k in
                       ("coverage", "rim", "floor", "own_P", "own_M", "own_F"))
            if arm[0] == "none" and arm[3] == 0:
                assert len({u["heights"] for u in chunk if u["renderer"] == "none"
                            and u["H"] == "0"}) == 1
            ep, em, ef = [float(r["pred_"+k])-float(r["truth_"+k]) for k in WORLDS]
            mae = [float(r["mae_"+k]) for k in WORLDS]
            v = [abs(ep-em), (abs(ep)+abs(em)+abs(ef))/3, abs(ep), abs(em), abs(ef),
                 abs(em-ef), sum(mae)/3, *mae, (abs(ep)+abs(em)-abs(ep-em))/2]
            assert np.isfinite(v).all() and min(v) >= -1.e-13
            values.setdefault((step, arm), []).append(v)
            if arm[0] == "gs":
                assert np.isfinite(float(r["rms"]))
                rms.setdefault((step, arm[1:]), []).append(float(r["rms"]))
    return {k: np.array(v) for k, v in values.items()}, rms


def measures(v):
    return dict(zip(KEYS, v.mean(0).tolist(), strict=True))


def test_gate(v):
    a = measures(v)
    return bool(a["L"] >= .02 and a["J"] >= .01 and
                min(a[k] for k in ("P", "M", "F", "MAE")) >= -.01)


def analyze(seed, step, inputs, tables):
    values, rms = inputs
    label = dict(seed=seed, step=step)

    def get(r, t, a, h, w=1, q=1):
        return values[step, (r, t, a, h, w, q)]

    for arm in ARMS:
        tables["arms"].append(label | dict(zip(FIELDS, arm, strict=True)) |
                              measures(values[step, arm]))

    # Rows are paired on angle, diameter and lighting before any averaging.
    def contrast(tag, delta):
        tables["effects"].append(label | dict(effect=tag, L_wins=int((delta[:, 0] > 0).sum()),
                                              J_wins=int((delta[:, 1] > 0).sum())) | measures(delta))

    for cube, keys in (("main", "RTAH"), ("gain", "RTWQ")):
        def value(bits):
            r = ("pull", "gs")[bits[0]]
            if cube == "main":
                return get(r, *bits[1:])
            return get(r, bits[1], 0, 1, *bits[2:])

        def average(fixed):
            return np.mean([value(b) for b in itertools.product((0, 1), repeat=4)
                            if all(b[pos] == level for pos, level in fixed.items())], axis=0)

        for i, key in enumerate(keys):
            contrast(cube+"_"+key, average({i: 0})-average({i: 1}))
            for j in range(i+1, len(keys)):
                interaction = (average({i: 0, j: 1})-average({i: 1, j: 1})
                               - average({i: 0, j: 0})+average({i: 1, j: 0}))
                contrast(cube+"_"+key+"x"+keys[j], interaction)
            if i:
                for level, r in enumerate(("pull", "gs")):
                    contrast(cube+"_"+key+"_"+r,
                             average({0: level, i: 0})-average({0: level, i: 1}))

    for r in ("pull", "gs"):
        def gain(bits):
            return get(r, bits[0], 0, 1, *bits[1:])

        parts = np.zeros((3, len(BLOCKS), len(KEYS)))
        for order in itertools.permutations(range(3)):
            b = [0, 0, 0]
            for i in order:
                prev = gain(b)
                b[i] = 1
                parts[i] += (prev-gain(b))/6
        net = gain((0, 0, 0))-gain((1, 1, 1))
        np.testing.assert_allclose(parts.sum(0), net, atol=1.e-12)
        contrast("whole_gain_"+r, net)
        for path, contrib in zip("TWQ", parts, strict=True):
            contrast("shapley_"+path+"_"+r, contrib)
        for a, h in itertools.product((0, 1), repeat=2):
            contrast(f"cut_minus_{r}_A{a}H{h}", get("none", 1, a, h)-get(r, 1, a, h))

    # R contrasts conditional on all three switches, plus descriptive strata at default.
    stack = []
    for t, a, h in MAIN:
        delta = get("pull", t, a, h)-get("gs", t, a, h)
        stack.append(delta)
        contrast(f"R_T{t}A{a}H{h}", delta)
    marginal = np.mean(stack, axis=0)
    direct = get("pull", *DEFAULT)-get("gs", *DEFAULT)
    gap = np.array(rms[step, DEFAULT])
    for i, block in enumerate(BLOCKS):
        info = dict(angle=block[0], diameter_m=block[1], changed=block[2], rms=gap[i])
        tables["default"].append(label | info | measures(direct[i:i+1]))
    for col, name in ((0, "angle"), (2, "changed")):
        for value in sorted(set(b[col] for b in BLOCKS)):
            take = [b[col] == value for b in BLOCKS]
            contrast(f"default_{name}_{value}", direct[take])
    wins = int((direct[:, 0] > 0).sum())
    tables["gate"].append(label | dict(rms_min=float(gap.min()), nonzero=int((gap > .001).sum()),
                                       default_wins=wins, marginal=test_gate(marginal),
                                       default=test_gate(direct),
                                       performance=bool(test_gate(marginal) and test_gate(direct)
                                                        and wins >= 6)))


def main():
    check()
    tables = {k: [] for k in ("arms", "effects", "default", "gate")}
    for seed in SEEDS:
        data = read(seed)
        for step in STEPS:
            analyze(seed, step, data, tables)
    for name, rows in tables.items():
        write(name+".csv", rows)
    final = [r for r in tables["gate"] if r["step"] == 100]
    verdict = dict(separable=all(r["nonzero"] >= 6 for r in final),
                   stable_advantage=all(r["performance"] for r in final))
    evidence = {p.name: digest(p) for p in sorted(HERE.glob("*.csv"))}
    (HERE/"result.json").write_text(json.dumps(dict(verdict=verdict, files=evidence), indent=2)
                                    +"\n", encoding="utf-8", newline="\n")
    print(final, verdict)


if __name__ == "__main__":
    main()
