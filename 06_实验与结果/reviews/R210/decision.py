"""Pairwise, whole-pixel voting for the two certified R210 setups."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA = "c0df9ea458af7e929f32838743bb00fea8a22569b09337bdd50b6c32bff45a90"


def layout(design="original"):
    if design == "original":
        return Fraction(1, 5), 155, 101
    if design == "middle":
        return Fraction(3, 10), 103, 95
    raise ValueError("unknown R210 design")


def requests(design="original"):
    """Keys for a complete two-strip readout in the central row."""
    h, center, n = layout(design)
    return [(j, k) for j in (1, 2, 3) for c in (-center, center)
            for k in range(c-n//2, c+n//2+1)]


def decide(values, design="original"):
    """Positive linear total readings keyed by (view, signed column).

    Divide the first two by their known relative gains beforehand. All views
    may use the same linear unit. Missing readings or inconsistent votes reject.
    """
    h, center, n = layout(design)
    raw = (HERE/"weights.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SHA:
        raise ArithmeticError("uncertified weight table")
    wt = json.loads(raw)[design]
    try:
        readings = {k: Fraction(values[k]) for k in requests(design)}
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    if any(y <= 0 for y in readings.values()):
        return None

    def measure(band, reflect):
        start = (-center if band.endswith("_W") else center)-n//2
        sums = [sum(w*readings[j, reflect*(start+i)] for i, w in enumerate(arr))
                for j, arr in enumerate(wt[band], 1)]
        return sums[0]+sums[1], sums[2]

    wins = {"H": 0, "O": 0, "P": 0}
    for band, reflect, ref, other in (("flat", 1, "H", "O"), ("flat", -1, "P", "O"),
                                       ("pit", 1, "H", "P")):
        a, b = measure(band+"_W", reflect)
        c, d = measure(band+"_E", reflect)
        delta = a*d-c*b
        if delta < 0:
            wins[ref] += 1
        if delta > 0:
            wins[other] += 1
    return next((name for name, nwin in wins.items() if nwin == 2), None)
