"""CPU replay of the predeclared synthetic comparisons and separately marked diagnostics."""
import argparse
import hashlib
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path

from area import exact, exclude, q, verify
from checks import masks, synthetic, negative_tests
from decision import decide
from optimality import balance
from polygon import screen
from render import render
from scenes import MAIN, PAIR, case, band, world

ROOT = Path(__file__).resolve().parent


def scores(spec, proof, witnesses):
    return {key: decide(spec, proof, witnesses, 0, step)
            for key, step in (("short", "0.4"), ("long", "0.92"))}


def summary(spec, proof, witness):
    verify(spec, proof)
    brief = {k: proof[k] for k in ("upper", "joint_min", "independent_min", "slack_independent",
                                  "slack_common", "slack_missing", "slack", "verdict")}
    return dict(brief, **scores(spec, proof, [witness]))


def trim(pair):
    ids = PAIR if pair else MAIN
    spec, physical = case(ids, pair), world(ids, pair)
    rows = [summary(spec, exclude(spec, **band(w, ids)), physical) for w in (0, "0.02", "0.04")]
    assert q(rows[0]["slack_independent"]) < 0 < q(rows[0]["slack"])
    assert rows[0]["short"]["status"] == "improves"
    if pair:
        assert rows[0]["joint_min"] == "5/7"
    else:
        assert [q(r["slack_common"]) > 0 for r in rows] == [True, True, False]
        assert q(rows[2]["slack_missing"]) > 0
        assert [r["long"]["area_strict"] for r in rows] == ["0", "0", "8/1575"]
    return dict(plane=render(spec, physical), comparisons=rows)


def subsets():
    checked = {}
    for count in range(1, 4):
        for ids in combinations(MAIN, count):
            spec, w = case(ids), world(ids, kind="low")
            observed = render(spec, w)
            assert observed["z"] == 0
            assert [cam["mean"] for cam in observed["reports"]] == [
                Q(9, 125) if i else Q(18, 25) for i in ids]
            checked["".join(map(str, ids))] = dict(p=w["p"], z=0,
                                                     means=[i["mean"] for i in observed["reports"]])
    assert len(checked) == 14
    return checked


def grid():
    spec, physical = case(), world()
    weights = band(0)["weights"]
    records, best, common = [], None, None
    for cm in range(47, 66):
        proof = screen(spec, Q(cm, 100), weights)
        verify(spec, proof)
        records.append({k: proof[k] for k in ("upper", "slack_common", "slack", "verdict")})
        if q(proof["slack_common"]) > 0:
            common = proof
        if proof["verdict"] == "excluded":
            best = proof
    assert best["upper"] == "57/100" and common["upper"] == "27/50"
    worst = screen(spec, "0.58", weights)
    dual = {p["upper"]: balance(spec, p) for p in (best, worst)}
    assert [d["relaxed_feasible"] for d in dual.values()] == [False, True]
    results = dict(grid=records, best=summary(spec, best, physical),
                   common_limit=summary(spec, common, physical), post_grid=dual)
    assert results["best"]["long"]["square_mean_lower"] == "23/1250"
    assert results["best"]["long"]["area_strict"] == "53/90"
    assert not results["common_limit"]["long"]["square_mean_strict"]
    packet = dict(spec=spec, proof=best, worlds=[physical])
    return results, packet


def relax():
    output = {}
    for name, changes in (("shift", {"shift": "0.35"}), ("mean", {"error": "0.02"}),
                          ("sidelobe", {})):
        spec = case(**changes)
        witnesses = [world()]
        if name == "sidelobe":
            for cam in spec["sources"]:
                cam["tail"] = "1/10"
            witnesses.append(world(kind="sidelobe"))
        elif name == "mean":
            # Additional direct witness after seeing the widened-budget unresolved result.
            low = world(kind="sidelobe")
            low["psfs"] = world()["psfs"]
            witnesses.append(low)
        proof = screen(spec, "0.57", band(0)["weights"])
        assert proof["verdict"] == "unresolved"
        report = scores(spec, proof, witnesses)
        assert report["long"]["status"] == ("reversible" if name != "shift" else "unresolved")
        output[name] = dict(scores=report, margin=proof["slack"])
        if name == "mean":
            output[name].update(posthoc_low=render(spec, witnesses[1]), required_bias="-1/125")
        if name == "sidelobe":
            output[name].update(low=render(spec, witnesses[1]),
                                complete_core_tail_threshold=1-Q(657, 718))
    return output


def compute():
    details, packet = grid()
    evidence = dict(scope="PC01 synthetic only", fixed=trim(False), pair=trim(True),
                    proper_subsets=subsets(), polygon=details, stress=relax(),
                    area_checks=masks(), random=synthetic(), rejected=negative_tests(packet["proof"]))
    files = sorted(p for p in ROOT.iterdir() if p.suffix == ".py" or p.name in {
        "prior.md", "protocol.md", "support-plan.md", "optimality-plan.md"})
    evidence["sha256_lf"] = {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                             for f in files}
    return exact(evidence), exact(packet)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use ordinary Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    evidence, packet = compute()
    print(evidence["polygon"]["best"])
    for name, item in (("proof.json", packet), ("evidence.json", evidence)):
        target = ROOT/name
        text = json.dumps(item, indent=2, sort_keys=True, allow_nan=False)+"\n"
        if args.save:
            target.write_text(text, encoding="utf-8", newline="\n")
        if target.read_text(encoding="utf-8") != text:
            raise ValueError("record mismatch in "+name)
        print(name, hashlib.sha256(text.encode()).hexdigest())
