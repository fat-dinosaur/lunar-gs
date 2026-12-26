"""Join historical checks to predesignated roles by shot and by whole orbit.

Does not read altimeter elevations or accept estimates. Score-free audit.
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def audit(roles, prior):
    def shot(row):
        return tuple(int(row[k]) for k in ("orbit","record","spot"))
    held = [r for r in roles if r["role"]=="south_lola"]
    prior_keys = {shot(r) for r in prior}
    reg = {shot(r) for r in held}
    if len(reg)!=len(held):
        raise ValueError("duplicate declared shot")
    old = Counter(s[0] for s in prior_keys)
    grouped = Counter(s[0] for s in reg)
    overlapping = sorted(old.keys() & grouped.keys())
    remaining = sorted(grouped.keys() - old.keys())
    spec = json.loads((HERE/"split.json").read_text(encoding="utf8"))
    return dict(n_legacy_unique=len(prior_keys),n_south=len(reg),
                identical_shots=len(reg & prior_keys), shared_orbits=overlapping,
                shared_orbit_history=[dict(orbit=o,legacy=old[o],southern=grouped[o])
                                      for o in overlapping],
                other_orbits=remaining,n_other=sum(grouped[o] for o in remaining),
                minimum_orbits=spec["min_south_orbits"],
                passes_orbit_count_after_exposure=len(remaining)>=spec["min_south_orbits"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--roles",type=Path,default=ROOT/"local/lalt/roles.csv")
    a=parser.parse_args()
    obj=audit(read(a.roles),read(ROOT/"01_基础知识/absolute_control/spot_checks.csv"))
    expected=json.loads((HERE/"exposure.json").read_text(encoding="utf8"))
    if obj!=expected:
        raise SystemExit("revisit declared group overlap before use")
    print(json.dumps(obj))
