"""PC01. Necessary flux inequalities on an arbitrary Lipschitz graph. No witness access."""
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple


def q(x):
    if type(x) is Q:
        if type(x.numerator) is not int or type(x.denominator) is not int or x.denominator <= 0:
            raise ValueError("unsafe Fraction payload")
        return Q(x.numerator, x.denominator)
    if type(x) not in (str, int):
        raise ValueError("use rational strings or native integers")
    return Q(x)


def exact(value):
    if type(value) is dict:
        return {k: exact(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return [exact(v) for v in value]
    if type(value) is Q:
        return str(q(value))
    if type(value) in (int, str, bool) or value is None:
        return value
    raise ValueError("unsupported output")


def row(v, n):
    if type(v) not in (tuple, list) or len(v) != n:
        raise ValueError("invalid vector")
    return tuple(map(q, v))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def minus(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def times(k, x):
    return tuple(k*a for a in x)


def corners(box):
    return tuple(product(box[:2], box[2:]))


def size(box):
    l, r, b, t = box
    return (r-l)*(t-b)


def rect(v):
    box = row(v, 4)
    l, r, b, t = box
    if l >= r or b >= t:
        raise ValueError("empty crop")
    return box


def inside(x, box):
    l, r, b, t = box
    return l <= x[0] <= r and b <= x[1] <= t


class View(NamedTuple):
    s: tuple
    rows: tuple
    area: Q
    mean: Q
    error: Q
    pad: Q
    tail: Q


def parse(v, slopes):
    s = row(v["s"], 2)
    rows = tuple(row(x, 4) for x in v["frame"])
    (a, b, l, r), (c, d, u, w) = rows
    det = abs(a*d-b*c)
    y, err, delta, radius, tail = [q(v[k]) for k in ("mean", "error", "shift", "radius", "tail")]
    if (not det or l >= r or u >= w or not 0 <= y <= 1 or min(err, delta, radius) < 0
            or not 0 <= tail < 1 or dot(slopes, map(abs, s)) >= 1):
        raise ValueError("invalid or folding camera")
    return View(s, rows, (r-l)*(w-u)/det, y, err, delta+radius, tail)


def model(spec):
    H = q(spec["H"])
    L = row(spec["L"], 2)
    if min(H, *L) < 0 or not spec["sources"]:
        raise ValueError("invalid prior or missing source")
    target = parse(spec["target"], L)
    x, y = target.rows
    if x[:2] != (1, 0) or y[:2] != (0, 1):
        raise ValueError("target must use Cartesian coordinates")
    return H, L, target, tuple(parse(u, L) for u in spec["sources"]), x[2:]+y[2:]


def coverage(L, t, i, B, zlo, zhi):
    """Face clearances in source coordinates for every target core event in B."""
    ext = [max(map(abs, B[j:j+2]))+t.pad for j in (0, 2)]
    gap = dot(L, ext)
    k = dot(L, map(abs, t.s))

    def high(z):
        return (z+gap)/(1-k if z+gap >= 0 else 1+k)

    hrange = (-high(-zlo), high(zhi))
    d = minus(i.s, t.s)
    margins = []
    for a, b, l, r in i.rows:
        n = a, b
        values = [dot(n, x)-dot(n, d)*h for x in corners(B) for h in hrange]
        pad = (abs(a)+abs(b))*(t.pad+i.pad)
        margins.extend((min(values)-pad-l, r-max(values)-pad))
    return dict(h_range=hrange, clearances=margins, covered=min(margins) >= 0)


def partition(A, boxes):
    """Exact areas grouped by the subset of guaranteed source windows."""
    def cuts(axis):
        ends = sorted({v for B in (A, *boxes) for v in B[axis:axis+2]})
        return tuple(zip(ends, ends[1:]))

    masses = {}
    for (l, r), (a, b) in product(cuts(0), cuts(2)):
        point = ((l+r)/2, (a+b)/2)
        group = tuple(i for i, box in enumerate(boxes) if inside(point, box))
        masses[group] = masses.get(group, Q(0))+(r-l)*(b-a)
    if sum(masses.values()) != size(A):
        raise ArithmeticError("partition failure")
    return masses


def calculate(spec, upper, boxes, weights):
    """Exclude [-H, upper] using sufficient coverage and nonnegative source weights."""
    H, L, t, sources, A = model(spec)
    upper = q(upper)
    n = len(sources)
    weights = row(weights, n)
    boxes = tuple(map(rect, boxes))
    if (not -H <= upper <= H or min(weights) < 0 or sum(weights) != 1 or len(boxes) != n
            or any(not inside(x, A) for B in boxes for x in corners(B))):
        raise ValueError("invalid band, crop or weights")
    proof = dict(upper=upper, boxes=boxes, weights=weights,
                 coverage=[coverage(L, t, i, B, -H, upper)
                           for i, B in zip(sources, boxes, strict=True)])
    if not all(c["covered"] or not w for c, w in zip(proof["coverage"], weights)):
        return dict(proof, verdict="uncovered")
    return evaluate(L, t, sources, weights, proof, partition(A, boxes))


def evaluate(L, t, sources, weights, proof, masses):
    n = len(sources)
    if min(masses.values()) < 0 or sum(masses.values()) != t.area:
        raise ArithmeticError("invalid cell areas")
    vertices = list(product(*[(-v, v) for v in L]))
    inv = [times(1/(1-dot(t.s, p)), p) for p in vertices]
    ratios = [tuple(1-dot(minus(i.s, t.s), w) for i in sources) for w in inv]
    mass = max(Q(0), t.area*(t.mean-t.error-t.tail))
    caps = tuple(min(i.area, i.area*(i.mean+i.error)/(1-i.tail)) for i in sources)
    cap = dot(weights, caps)
    joint_min = min(dot(weights, r) for r in ratios)
    separate = [1-dot(L, map(abs, i.s)) for i in sources]
    crude = dot(weights, separate)/(1+dot(L, map(abs, t.s)))
    if not 0 < crude <= joint_min:
        raise ArithmeticError("invalid area ratio")

    cells = []
    leakage = crop = Q(0)
    for active, volume in sorted(masses.items()):
        missing = [j for j in range(n) if j not in active and weights[j] > 0]
        lost = max(sum((weights[j]*r[j] for j in missing), Q(0)) for r in ratios)
        low = min(sum((weights[j]*r[j] for j in active), Q(0)) for r in ratios)
        leakage += volume*lost
        if missing:
            crop += volume
        cells.append(dict(active=active, area=volume, max_missing=lost, min_covered=low))

    # Fractional knapsack. A cell's brightness mass lies in [0, area].
    need, minimum = mass, Q(0)
    for c in sorted(cells, key=lambda x: x["min_covered"]):
        take = min(need, c["area"])
        minimum += take*c["min_covered"]
        need -= take
    if need or minimum < max((mass-crop)*joint_min, mass*joint_min-leakage):
        raise ArithmeticError("inconsistent flux relaxation")
    return dict(proof, mass=mass, caps=caps, cap=cap, vertices=inv, ratios=ratios,
                joint_min=joint_min, independent_min=crude, leakage=leakage, crop=crop, cells=cells,
                slack_independent=max(Q(0), mass-crop)*crude-cap,
                slack_common=max(Q(0), mass-crop)*joint_min-cap,
                slack_missing=mass*joint_min-leakage-cap, slack=minimum-cap,
                verdict="excluded" if minimum > cap else "unresolved")


def exclude(spec, upper, boxes, weights):
    return exact(calculate(spec, upper, boxes, weights))


def verify(spec, proof):
    """Strict replay. Never trust supplied bounds or a witness flag."""
    import json
    if "boxes" in proof:
        value = exclude(spec, proof["upper"], proof["boxes"], proof["weights"])
    else:
        from polygon import screen
        value = screen(spec, proof["upper"], proof["weights"])
    if json.dumps(value, sort_keys=True) != json.dumps(proof, sort_keys=True, allow_nan=False):
        raise ValueError("certificate did not replay")
    return value["verdict"]
