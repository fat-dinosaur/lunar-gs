"""Join independently recalculated R338 flags to E065 left gate and lineage on the same pixels."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roots346 as root
from photo.photo346 import gates, counts


def transitions(g0, g1):
    for x in (g0, g1):
        assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    return {"closed_closed": (g0 == 0) & (g1 == 0), "closed_open": (g0 == 0) & (g1 > 0),
            "open_closed": (g0 > 0) & (g1 == 0), "open_open": (g0 > 0) & (g1 > 0)}


def four(mask, first, last):
    return dict(n=root.n(mask), neither=root.n(mask & ~first & ~last),
                only_D=root.n(mask & first & ~last), only_PDSA=root.n(mask & ~first & last),
                both=root.n(mask & first & last))


def audit(run, polar):
    # First verify the independent table, before deriving associations.
    h, d, init, end = root.states(run, polar)
    coarse = d["coarse"]
    t = gates(run, polar, check=True)
    with (HERE/"photo/counts.csv").open(encoding="utf8", newline="") as fp:
        assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in row.items()} for row in counts(t)]
    assert np.array_equal(d["uv"][coarse], np.column_stack([t.x, t.y]))
    for k, view in dict(init=init, **end).items():
        assert np.array_equal(view["good"][coarse], t.back[k])
    def read(stage):
        f = f"PDSA/{stage}_gate.npz"
        a = root.f.reader.fields(run/f, h[f], ("gate",))["gate"]
        assert a.shape == root.f.g.SHAPE and a.dtype.kind == "f"
        return a[t.y, t.x]

    g0, g1 = read("init"), read("final")
    masks = transitions(g0, g1)
    assert (sum(v.astype(int) for v in masks.values()) == 1).all()
    initial = json.loads((HERE/"roots.json").read_bytes())
    assert h == initial["files"]
    common = t.back["D"] & t.back["PDSA"]
    report = dict(direct_max=t.max_abs_zncc_diff,
                  common_sgbm_D_then_PDSA=four(common, t.passed["D", "sgbm"], t.passed["PDSA", "sgbm"]),
                  common_init_D_then_PDSA=four(common, t.passed["D", "init"], t.passed["PDSA", "init"]))
    for arm, alt in (root.ARMS, root.ARMS[::-1]):
        rows = report[arm] = {}
        groups = root.subsets(t.back["init"], t.back[arm], t.back[alt])
        for key in ("rescued", "new", "only", "common"):
            use = groups[key]
            frozen = initial["arms"][arm][key]
            assert frozen["n"] == root.n(use)
            # A universal statement in the sealed replay makes extra intersections exact.
            assert all(frozen[k]["majority"] == frozen["n"] for k in ("both", "far", "away", "stay"))
            row = rows[key] = {}
            for label, mask in dict(all=np.ones_like(use), **masks).items():
                sel = use & mask
                sg, ini, opp = (t.passed[arm, base] for base in ("sgbm", "init", alt))
                row[label] = dict(n=root.n(sel), sgbm=root.n(sel & sg), init=root.n(sel & ini),
                                  other=root.n(sel & opp), every=root.n(sel & sg & ini & opp),
                                  no_gain=root.n(sel & t.down[arm, "sgbm"]))
            for k in row["all"]:
                assert sum(row[tag][k] for tag in masks) == row["all"][k]
        # Post-hoc subset: even with original-image support, is outside-root mass necessary?
        valid = np.zeros_like(coarse)
        valid[coarse] = t.back[arm] & t.passed[arm, "sgbm"]
        assert root.n(valid) == rows["rescued"]["all"]["sgbm"]
        if root.n(valid):
            scene = root.f.model(run, arm, h)
            x = root.stress(*scene, d, dict(end[arm], good=valid))
            rows["sgbm_pass_removal"] = {mode: {cut: x[mode][cut] for cut in root.CUTS}
                                         for mode in root.MODES}
            del scene
    assert h == root.pin(run)
    return report


if __name__ == "__main__":
    opt = root.args()
    root.write(audit(opt.run, opt.polar), opt.output)
