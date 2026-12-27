"""R207. Regenerate the 24 positive-area kernel specifications. Log weights are rational."""
from fractions import Fraction as Q
import json
from pathlib import Path

from area import STARTS, sweep, word
from directed import I, S, require, show


def bins(terms):
    # Each entry is (axial interval, step index, exact natural-log weight).
    groups = []
    for box, index, weight in sorted(terms, key=lambda item: item[0].lo):
        if not groups or box.hi-groups[-1][0] > I(".99").lo:
            groups.append([box.lo, box.hi, []])
        group = groups[-1]
        group[1] = max(group[1], box.hi)
        group[2].append((index, weight))
    return groups


def design(h, l, side, left, right):
    """Each block is a sum of exp(weight) times the corresponding AREA step kernel."""
    steps = word(h, l, side)
    n = len(steps)
    details = []
    _, high, low, jac, _ = sweep(h, l, I.box(left, right), steps, True, details)
    charge = Q(max(0, (side*jac).hi), S)
    top = Q((side*high).lo, S*n)
    bottom = (Q((side*low).hi, S)+charge)/n
    by_camera = [[], [], []]
    b = Q(0)
    for i, (idx, u, q, gh, gl) in enumerate(details):
        ch = Q((side*gh).lo, S)
        cl = Q((side*gl).hi, S)
        w = b+side*(ch-top)
        following = b+side*(ch-cl-top+bottom)
        require(side*(b-w)+ch == top, "H bound")
        require(side*(following-w)+cl == bottom, "L bound")
        by_camera[idx].append((q, i, w))
        by_camera[2].append((u, i, b))
        b = following
    require(side*b == charge, "end correction")
    return top, bottom, [bins(terms) for terms in by_camera]


def certificate():
    zones = []
    evidence = json.loads(Path(__file__).with_name("area.json").read_text(encoding="ascii"))
    for spec, plain in zip(STARTS, evidence["zones"], strict=True):
        top, bottom, cams = design(*spec)
        require(top >= Q(plain["H_signed_lower"]), "high")
        require(bottom <= Q(plain["L_signed_upper_including_penalty"]), "low")
        counts = [len(cam) for cam in cams]
        require(counts == [1, 1, 2], "group count")
        blocks = [z for cam in cams for z in cam]
        width = max(hi-lo for lo, hi, terms in blocks)
        require(width <= I(".99").lo, "diameter")
        terms = [len(items) for lo, hi, items in blocks]
        require(sum(terms) == 2*plain["length"], "terms")
        bound = max(abs(w) for lo, hi, items in blocks for i, w in items)
        zones.append(dict(templates=list(spec[:2]), side=spec[2], counts=counts,
                          axial_width_upper_m=show(width), terms=terms,
                          abs_log_weight_upper=show(-((-bound.numerator*S)//bound.denominator))))
    return dict(readings=sum(sum(z["counts"]) for z in zones), groups=zones)


if __name__ == "__main__":
    result = json.dumps(certificate(), indent=2, sort_keys=True)+"\n"
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        require(target.read_text(encoding="ascii") == result, "check archived pack")
    print(result, end="")
