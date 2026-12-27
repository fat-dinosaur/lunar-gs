"""R224: exact two-point obstruction and continuous upper bound."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import sys
import json
import hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "R219"))
import certificate as r
from certificate import (I, S, a, b, w, g, K, scale, sine, sixth, dot, ln,
                         DEN, TWO, DIV, ONE, need, decay, diam)

C, Y, gain = I(".028"), I(23), I(".001052")
dx, dy = I("-.18"), I("-.24")


def flat(x, y, bare=False):
    f = scale*(g[0]*x+g[1]*y).sq()
    if bare:
        return f
    t = (y/Y).sq()
    return f + C*y/sixth(ONE+t.sq()*t)*sine(K*x)


def at(x, y, direction=dx, bare=False):
    z = TWO*decay((x.sq()+y.sq())/DIV).sq().sq().sq()
    p = -x*z/DEN, -y*z/DEN
    f, response = [], []
    for j in range(3):
        u, v = x-a[j][0]*z, y-a[j][1]*z
        if j == 2:
            u += direction
            v += dy
        f.append(flat(u, v, bare))
        response.append(ln((ONE-dot(b[j], p))/(ONE-dot(w[j], p))))
    return f, response


def obstruction(direction):
    # At y=0 all projected ordinates share the same small positive base.
    for aj in a:
        need(aj[1].b < 0 and (-2*aj[1]).b < (-dy).a, "common transverse sign")
    pair = []
    for x in (-30, 30):
        f, photo = at(I(x), I(0), direction, bare=True)
        m = [p-q for p, q in zip(photo, f)]
        pair.append([m[2]-m[0], m[2]-m[1]])
    # Upper bound for the change of either signed difference is C*0.24.
    bound = (pair[0][1]-pair[1][0])/2+C*dy
    same = (pair[0][0]-pair[1][0])/2+C*dy
    need(same.a > I(".039").b, "free exposures")
    return dict(dx=direction.fmt(), bare31_and_32= [[v.fmt() for v in q] for q in pair],
                locked_lower=bound.fmt(), free_lower=same.fmt())


@lru_cache(maxsize=150000)
def vertex(i, j):
    x, y = I.raw(i*S//256, i*S//256), I.raw(j*S//256, j*S//256)
    f, photo = at(x, y)
    photo[2] += gain
    return (diam([p-l for p, l in zip(photo, f)]), diam(photo),
            max(u.b for u in f), flat(x, y).a)


def certify():
    counts = Counter()
    cap_cells = worst = 0
    lower = S
    stack = [(-72*256, -72*256, 144*256)]
    bound, switch, floor = I(".03976").a, I("1.027").a, I("-.423").a
    while stack:
        i, j, h = stack.pop()
        corners = [vertex(i+u, j+v) for u in (0, h) for v in (0, h)]
        err = (S*h*h+250*65536-1)//(250*65536)
        raw, photo, top = [max(c[k] for c in corners)+err for k in range(3)]
        low = min(c[3] for c in corners)-err
        clip = top > switch
        full = max(raw, photo) if clip else raw
        if full <= bound and low >= floor:
            counts[h] += 1
            worst = max(worst, full)
            lower = min(low, lower)
            cap_cells += int(clip)
        else:
            need(h % 2 == 0, (i, j, h, full, low))
            h //= 2
            stack.extend((i+u, j+v, h) for u in (0, h) for v in (0, h))
    need(sum(v*h*h for h, v in counts.items()) == (144*256)**2, "area")
    return dict(side_m=144, scale=S, step_in_256ths=dict(sorted(counts.items())),
                cells=sum(counts.values()), tested_clip=cap_cells,
                upper_units=worst, floor_units=lower)


def main():
    need((I(2).log()*2 + I("1.15").log()).a > I("1.515").b, "contrast")
    data = dict(source_sha256=hashlib.sha256(Path(r.__file__).read_bytes().replace(
        b"\r\n", b"\n")).hexdigest(), direction=[obstruction(u) for u in (dx, -dx)],
        certificate=certify())
    result = json.dumps(data, indent=2)+"\n"
    out = HERE/"bounds.json"
    if sys.argv[1:] == ["--create"]:
        with out.open("x", encoding="ascii", newline="") as f:
            f.write(result)
    need(result == out.read_text("ascii"), "replay")
    print(result)


if __name__ == "__main__":
    main()
