"""Rule out the joint untrimmed targets over a continuum, using fixed points."""
import json
import sys
from pathlib import Path
from bounds import (I, S, need, sine, K, a, TWO, DIV, decay, at, dx, dy, sixth, flat)


def sample(x, y, j):
    x, y = I(x), I(y)
    z = TWO*decay((x.sq()+y.sq())/DIV).sq().sq().sq()
    f, p = at(x, y, bare=True)
    constant = (p[2]-f[2])-(p[j]-f[j])

    def wave(i):
        s = x-a[i][0]*z+(dx if i == 2 else I(0))
        v = y-a[i][1]*z+(dy if i == 2 else I(0))
        v6 = v.sq()*v.sq()*v.sq()
        need(v6.a > 0, "ordinate")
        return lambda Y, Y6: sine(K*s)*v*Y/sixth(v6+Y6)

    old, new = wave(j), wave(2)
    return constant, lambda Y, Y6: old(Y, Y6)-new(Y, Y6)


def run():
    # For C <= .026 the axial points suffice for all Y>0.
    lower = (sample(-30, 0, 1)[0]-sample(30, 0, 0)[0])/2+I(".026")*dy
    target = I(".0398")
    need(lower.a > target.b, "small C")
    # For C >= .026 and Y >= 21.5 use monotonicity at just one dark point.
    corner = flat(I(64), I(-64), bare=True)
    dark = flat(I(22), I(-39), bare=True)
    t = (I(39)/I("21.5")).sq()
    gap = corner-dark+I(".026")*39*sine(K*22)/sixth(1+t.sq()*t)
    need(gap.a > (I(2).log()*2 + I("1.15").log()).b, "large Y")
    pairs = [(-30, -3, 21, -18), (-28, -12, 26, -12), (-25, -16, 23, -16)]
    terms = [(sample(x, y, 0), sample(u, v, 1)) for x, y, u, v in pairs]
    box = [(0, I("21.5").b)]
    counts = [0]*len(terms)
    smallest = S
    total = 0
    while box:
        low, high = box.pop()
        Y = I.raw(low, high)
        Y6 = Y.sq()*Y.sq()*Y.sq()
        for i, ((w, p), (e, q)) in enumerate(terms):
            bound = (w-e+I(".026", ".028")*(p(Y, Y6)-q(Y, Y6)))/2
            if bound.a > target.b:
                smallest = min(smallest, bound.a)
                counts[i] += 1
                total += high-low
                break
        else:
            mid = (low+high)//2
            need(low < mid < high, ("unresolved Y", Y.fmt()))
            box.extend([(low, mid), (mid, high)])
    need(total == I("21.5").a, "Y coverage")
    return dict(small_C_lower=lower.fmt(), large_Y_log_span=gap.fmt(), pairs=pairs,
                leaves=counts, min_lower_units=smallest, scale=S)


if __name__ == "__main__":
    out = Path(__file__).with_name("trade.json")
    text = json.dumps(run(), indent=2)+"\n"
    if sys.argv[1:] == ["--create"]:
        with out.open("x", encoding="ascii", newline="") as f:
            f.write(text)
    need(text == out.read_text("ascii"), "trade")
    print(text)
