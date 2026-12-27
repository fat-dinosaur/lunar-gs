"""R199 post-freeze checks. Reuse R196 only for its trace, then verify separately."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "R196"
own = runpy.run_path(str(HERE / "independent.py"))
require, radical, segment = [own[k] for k in ("require", "radical", "check_segment")]


def load_original():
    for name, digest in (
        ("certificate.py", "9cd46077bb865deefa6fea76a1038df07072baa8c9de5d60f42bf8121e71f724"),
        ("certificate.json", "f0c10db16986fbff3d4d8d8318c306b85a710e3ad848053dffbd85f6bf024290"),
    ):
        blob = (REF/name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(blob).hexdigest() == digest, name)
    original = runpy.run_path(str(REF/"certificate.py"))
    frozen = json.loads((REF/"certificate.json").read_text("ascii"))
    return original, frozen


def read_trace(program, frozen):
    # Replay R196's decision primitive; this part does NOT independently prove it.
    S, I, cell = (program[k] for k in ("S", "I", "check_cell"))
    require(S == 10**15 and S == frozen["integer_scale"], "scale")
    end, split = 82*S//100, 46*S//100
    trace = []
    stack = [(-end, split, False, 0), (split, end, True, 0)]
    while stack:
        l, r, shift, depth = stack.pop()
        require(l < r and ((r <= split and not shift) or (l >= split and shift)), "partition")
        vals, law = cell(I.raw(l, r), shift)
        if max(vals) < 0:
            trace.append((l, r, shift, law, depth, *vals))
        else:
            require(depth < 38, "uncertified")
            m = (l+r)//2
            stack.extend([(l,m,shift,depth+1), (m,r,shift,depth+1)])
    trace.sort()
    require(trace[0][0] == -end and trace[-1][1] == end, "endpoints")
    require(all(a[1] == b[0] for a,b in zip(trace, trace[1:])), "gaps")
    summary = dict(cells=len(trace), depth=max(t[4] for t in trace),
                   counts=dict(Counter(t[3] for t in trace)), units=S,
                   largest_residuals=[max(t[i] for t in trace) for i in range(5,9)],
                   narrowest=list(min(trace, key=lambda t:t[1]-t[0])),
                   fingerprint=sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest())
    require(frozen["negative"] == summary, "trace mismatch")
    return trace


def q_bounds(b):
    ends = []
    for c in (own["C"]-F("5e-15"), own["C"]+F("5e-15")):
        for y in radical(c*c-b*b):
            ends.append(-b/(c+y))
    return min(ends), max(ends)


def verify_cells(trace, scale):
    # New tests on the expanded half-angle bands; never use the R196 margins.
    hardest = [None, None]
    laws = Counter()
    for l, r, shift, law, depth, *_ in trace:
        left = q_bounds(F(r, scale))[0]
        right = q_bounds(F(l, scale))[1]
        require(-F(".53") <= left < right <= F(".53"), "change of variable")
        delta = -F(".0036242") if shift else F(0)
        upper = segment(left, right, law, "LS", False, F(".04")-delta)
        lower = min(segment(left, right, "LS", f, True, F(".04")+delta) for f in ("L","LS"))
        for i, val in enumerate([upper,lower]):
            require(val < 0, ("sign", i, l, r, law, depth))
            if hardest[i] is None or val > hardest[i][0]:
                hardest[i] = (val, l, r, law)
        laws[("shift" if shift else "zero") + "_" + law] += 1
    return dict(cells=len(trace), selected=dict(laws),
                max_cross_products_ceil_1e13=[
                    [own["outward"](value, True), l, r, law] for value,l,r,law in hardest])


def point(frozen):
    """Check the printed endpoints with exact products and exp signs (no logs)."""
    def scalar(v):
        return v if type(v) is tuple else (F(v), F(v))

    def add(*xs):
        return tuple(sum(b) for b in zip(*map(scalar, xs)))

    def mul(x, y):
        corners = [a*b for a in scalar(x) for b in scalar(y)]
        return min(corners), max(corners)

    def sub(x, y):
        return add(x, mul(y, -1))

    def div(x, y):
        l, u = scalar(y)
        require(l > 0, "zero in denominator")
        return mul(x, (1/u, 1/l))

    def root(x):
        l, u = scalar(x)
        return radical(l)[0], radical(u)[1]

    def unit(z):
        n = root(sum(a*a for a in z))
        return [div(a, n) for a in z]

    def inside(box, ends, log=False):
        l, u = map(F, ends)
        if log:
            require(0 < l < u < 1, "small positive log")
            l, u = own["exp_hi"](l), own["exp11"](u)
        a, b = scalar(box)
        require(l <= a <= b <= u, "missed " + str(ends))

    positive = frozen["positive"]
    s, v = unit(own["s"]), unit(own["v"])
    axis = unit([F(1), F(".04637")])
    te = -F(".53726844")
    k = sub(mul(s[1], 63), mul(s[2], 77))
    d = own["D"]
    m = root(div(sub(1-te*te, div(mul(k, k), d)), d))
    t = [te, add(div(mul(k,63),d), mul(m,77)), sub(mul(m,63),div(mul(k,77),d))]
    z = (F(".03790816623203"), F(".03790816623204"))
    # Use adjacent Taylor sums to avoid widening the printed east coordinate.
    from math import factorial
    x = F(-1,2)
    h = sum(x**i/factorial(i) for i in range(21))
    r = ((h+x**21/factorial(21))/16, h/16)
    require(z[0] <= r[0] <= r[1] <= z[1], "slope enclosure")
    east = [add(mul(32, axis[i]), div(mul(mul(32,r),v[i]), v[2])) for i in (0,1)]
    for name, vals in [("axis",axis), ("east",east), ("t",t)]:
        for box, ends in zip(vals, positive[name], strict=True):
            inside(box, ends)

    def intensity(y):
        return sub(y[2], mul(r, add(mul(y[0],axis[0]), mul(y[1],axis[1]))))

    S,T,E = map(intensity, (s,t,v))
    K = div(add(s[2], v[2]), add(t[2], v[2]))
    flat = mul(K, div(t[2], s[2]))
    lambert = div(T,S)
    ls = mul(lambert, div(add(S,E), add(T,E)))
    inside(K, positive["flat_span"], True)
    for i, ratio in enumerate((lambert, ls)):
        inside(div(ratio, flat), positive["point_above"][i], True)
    return 3+2+2+1+2


def main():
    require(own["certificate"]() == json.loads((HERE/"independent.json").read_text("ascii")),
            "independent result")
    program, frozen = load_original()
    trace = read_trace(program, frozen)
    return dict(point_boxes=point(frozen), **verify_cells(trace, frozen["integer_scale"]))


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2))
