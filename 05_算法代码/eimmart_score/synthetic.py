"""Only invented scores, in the original order of the EIMMARTA horizontal design."""
from collections import defaultdict
from .population import METHODS, SIZES, design

STEPS = (.5, .375, .25, .0625, .1875, .0625, .125, .125, 0., .125)


def fixture(full=True):
    """With full support, error differences reduce to differences of known slot offsets."""
    centers, order, blocks, edges = design()
    same = defaultdict(list)
    for e in edges:
        if e.kind == "same":
            same[e.window].append(dict(key_a=e.a, key_b=e.b, bin15=e.bin15, inv_weight=e.denominator))
    rows, by_key = [], {}
    for i, c in enumerate(centers, 1):
        w = c["window"]
        position = dict(site=w, key=f"{i:03}", orbit=int(c["orbit"]), frames=int(c["frames"]),
                        point_keys=blocks[w], same_edges=len(same[w]))
        spots = []
        for j, k in enumerate(blocks[w]):
            _, frame, slot = map(int, k.split("/"))
            spot = dict(key=k, record=frame, spot=slot)
            for domain, n in SIZES.items():
                values = [j + slot*s for s in STEPS[:n]] if full else [None]*n
                spot[domain] = dict(point_full=full, disc_full=full, point_m=values.copy(),
                                    disc_m=values, reason="" if full else "empty")
            spots.append(spot)
            by_key[k] = dict(window=w, local_id=k, relative_mm=1000*j if full else None,
                             reason="" if full else "prediction_missing")
        rows.append(dict(binding=dict(position=position, methods=list(METHODS)), spots=spots,
                         result=dict(status="ok" if full else "weak"), same_edges=same[w]))
    return rows, [by_key[k] for w, k in order]


def with_pressure(rows):
    """Synthetic receipt flags only. No tables or predicted terrain patches."""
    for row in rows:
        for spot in row["spots"]:
            ok = spot["common"]["disc_full"]
            spot["pressure"] = {
                str(r): dict(circle_full=ok, box_full=ok, slice=[u, v], nodes_full=(v-u)**2 if ok else 0,
                             interpolation_m=[.01]*10 if ok else None,
                             numerical_m=[1.e-7]*10 if ok else None)
                for r, u, v in ((3, 4, 13), (6, 0, 17))}
    return rows


def boundary_fixture():
    """1 cm strict counterexample. Same-frame slope per channel averaged over this design."""
    from fractions import Fraction as F
    rows, records = fixture()
    slope = sum(abs(int(e.b[-1])-int(e.a[-1]))*e.weight for e in design()[-1] if e.kind == "same")
    step = float(F(1, 100)/slope)
    for r in records:
        r["relative_mm"] = 0
    for row in rows:
        for s in row["spots"]:
            s["common6"]["disc_m"][2:4] = [s["spot"]*step, 0.]
    return rows, records


def audit():
    """Small reproducible summary. No external dataset or caller-supplied observation."""
    from .pressure import channel_summary, horizontal_plan
    from .score import score
    from .rehearsal import rehearse
    from .population import PINS, require

    rows, rec = fixture()
    trials, full, strata = score(rows, rec, True)
    demo = rehearse(rows)
    shifted = horizontal_plan(with_pressure(rows), rec)
    channel = channel_summary(rows, rec)
    for v in channel["contrasts"]:
        key = v["comparator"]+"_vs_"+v["candidate"]
        nominal = full["groups"]["same_disc"][v["mask"]]["pairs"][key]["5"]
        require(v["exact_gain_m"] == nominal["exact"]["net_m"], "channel zero mismatch")
    _, near, _ = score(*boundary_fixture(), extension=False)
    primary = near["primary"]
    return dict(study="E020", data="synthetic_only", geometry_sha256=PINS,
                trials=len(trials), strata=len(strata), rehearsal=demo,
                channel_exact={c["comparator"]+"_vs_"+c["candidate"]: c["exact_gain_m"]
                               for c in channel["contrasts"]},
                horizontal_anchors=len(shifted["contrasts"]),
                displaced_bounds=shifted["computed_displaced_bounds"],
                full=dict(primary=full["primary"]["passes"], secondary=full["secondary"],
                          traditional=full["traditional"], additional=full["additional"],
                          crosscheck=full["crosscheck"]),
                threshold=dict(net_m=primary["net_m"], exact_net_m=primary["exact"]["net_m"],
                               passes=primary["passes"], binary64=primary["binary64"],
                               delta=near["fp_comparison"]["prior_vs_gs"]))


if __name__ == "__main__":
    from argparse import ArgumentParser
    from hashlib import sha256
    import json
    from pathlib import Path

    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    path = Path(__file__).with_suffix(".json")
    if args.save and not path.exists():
        with path.open("xb") as target:
            target.write(raw)
    if path.read_bytes() != raw:
        raise ValueError("synthetic audit mismatch")
    print(path.name, sha256(raw).hexdigest())
