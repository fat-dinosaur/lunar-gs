"""Post-disclosure checks only. No scores are fed to either reconstruction method."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial as t


def inspect_world(name, scene, sealed, index):
    p = t.packet(scene)
    raw = t.rival.arc(p, probes=True)
    arms, _ = t.ak.decide(p, t.estimate)
    arms["continuous"] = t.ak.continuous(p, arms["main"])
    raw.update({k: arms[k] for k in ("main", "continuous", "no_rival")})
    obs = t.digest((p.left, p.right, p.old, p.f, p.B, p.cx, p.cy))
    assert obs == sealed["observations"]
    for k, pick in raw.items():
        if k not in sealed["choices"]:
            assert k in ("swap", "no_cover", "no_cover_gap")
            continue
        state = t.ak.materialize(p, pick)
        expected = np.where(pick.take, pick.proposal, p.old)[p.known]
        sig = t.digest((pick.take, np.round(expected, 9), np.round(state["gray"], 9),
                        np.round(state["scale"], 9),
                        np.round(t.gs.field.covariance(state["quat"], state["scale"]), 10)))
        assert sig == sealed["choices"][k], "drift"
    known, d, tag, visible = p.known, scene["d"], scene["tag"], scene["visible"]
    exact = 1000.*p.k/d
    good = known & (abs(1000.*p.k/p.old-exact) <= 10.)
    bad = known & ~good
    sets = {"all": known}
    if name == "M":
        sets.update(block=(tag & 1) > 0, single_down=((tag & 2) > 0) & (p.old < d),
                    single_up=((tag & 2) > 0) & (p.old > d))
    if name == "N":
        sets.update(blocked=~visible, common=visible)
    if name in ("L", "P"):
        sets.update(periodic=(tag & 4) > 0)
    assert np.array_equal(raw["arc"].take, raw["swap"].take)
    assert np.all(~raw["arc2"].take | raw["no_cover"].take)
    assert np.all(~raw["continuous"].take | raw["main"].take)
    assert np.all(~raw["main"].take | raw["no_rival"].take)
    control = t.render(p, raw["arc2"], None)[0]
    correct = abs(control-exact) <= 10.
    result = []
    for arm in ("arc", "arc2", "arc2_raw", "swap", "no_cover", "no_cover_gap", "main", "continuous", "no_rival"):
        pick = raw[arm]
        z = t.render(p, pick, None)[0]
        ok = abs(z-exact) <= 10.
        for group, mask in sets.items():
            g, b = good & mask, bad & mask
            result.append(dict(scene=index, domain=group, arm=arm, G=t.count(g), W=t.count(b),
                               take=t.count(mask & pick.take), F=t.count(b & ok),
                               D=t.count(g & ~ok), gain_vs2=t.count(b & ok & ~correct),
                               loss_vs2=t.count(b & ~ok & correct),
                               d_vs2=t.count(g & ~ok & correct),
                               restore_vs2=t.count(g & ok & ~correct)))
    return result


def main():
    opts = argparse.ArgumentParser()
    opts.add_argument("--save", action="store_true")
    do_save = opts.parse_args().save
    sealed = json.loads((t.HERE/"sealed.json").read_text(encoding="utf8"))
    rows = []
    for i, (name, scene) in enumerate(t.make().items(), start=1):
        rows.extend(inspect_world(name, scene, sealed[i-1], i))
    content = t.table(rows)
    if do_save:
        t.save("after.csv", content)
    else:
        assert (t.HERE/"after.csv").read_text(encoding="utf8") == content
    print("Post-disclosure checks", len(rows))


if __name__ == "__main__":
    main()
