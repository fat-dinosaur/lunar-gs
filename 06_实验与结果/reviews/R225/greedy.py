"""R225. Two relative shifts only. Standard-library directed intervals."""
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE.parent / "R219/certificate.py"))
I, S, need, ln, decay, a, b, w, dot, sun, views = (
    base[k] for k in "I S need ln decay a b w dot sun views".split())
half = base["lib"]["D"]/2
D1, D2, D3 = [s[2]+v[2] for s, v in zip(sun, views, strict=True)]
need((D1-D3).a <= 0 <= (D1-D3).b and D2.a > D1.b > S, "lock")
# D3=D1 by design, exactly. Normalize intensities by the light's up component.
ell = [I(0), ln(D2/D1)]
one = I(1)
unit_cm = S//100
need(unit_cm*100 == S, "units")


def point(s, y, j):
    """True z stays in the interval. Work in rotated baseline coordinates."""
    z = I(0, 2)
    ax, ay = a[j]
    for _ in range(9):
        x, v = s+ax*z, y+ay*z
        q = x.sq()+v.sq()
        z = 2*decay(I.raw(q.a//2048, -((-q.b)//2048)))
    return z, ((s+ax*z)*(-z)/1024, (y+ay*z)*(-z)/1024)


def side(sign, y10, dx, dy, n):
    start = -30*sign*S
    s = I.raw(start, start)
    lo = hi = start
    total = I(0)
    first = 0
    closest = S
    for i in range(n):
        if s.b < start:
            j = 0
        else:
            need(s.a >= start, ("ambiguous greedy choice", sign, y10, i))
            j = 1
        if i:
            closest = min(closest, max(s.a-start, start-s.b))
        first += 1-j
        y = I.raw((10*y10-i*dy)*unit_cm, (10*y10-i*dy)*unit_cm)
        z, p = point(s, y, j)
        lam = ln((one-dot(b[2], p))/(one-dot(b[j], p)))
        ls = lam+ell[j]+ln((one-dot(w[j], p))/(one-dot(w[2], p)))
        t, u = sign*lam, sign*ls
        term = I.raw(min(t.a, u.a), min(t.b, u.b))
        # West uses the larger flat ratio, east the smaller (zero).
        total += term-ell[j] if sign == 1 else term
        jump = (1-2*j)*half*z-dx
        need(jump.a > 0 if j == 0 else jump.b < 0, "inward jump sign")
        s += jump
        lo, hi = min(lo, s.a), max(hi, s.b)
    need(-32*S < lo < hi < 32*S and y10 <= 280, "support")
    return total, dict(first=first, last_s=s.fmt(), width_upper=I.raw(hi-lo, hi-lo).fmt()[0],
                       closest_to_switch_m=I.raw(closest, closest).fmt()[0])


def evaluate(x_cm, y_cm, y10):
    n = 20*y10//y_cm
    dx = I.raw(x_cm*unit_cm, x_cm*unit_cm)
    (west, west_info), (east, east_info) = (
        side(sign, y10, dx, y_cm, n) for sign in (1, -1))
    total = west+east
    t = (total-n*I(".08"))/2
    need(-8*S <= t.a <= t.b <= 8*S, "exp range")
    exp_neg = base["exp_neg"]
    ratio = I.raw(exp_neg(-t.lo()).a if t.a < 0 else (one/exp_neg(t.lo())).a,
                  exp_neg(-t.hi()).b if t.b < 0 else (one/exp_neg(t.hi())).b)
    info = dict(Y_dm=y10, N=n, final_y_cm=10*y10-n*y_cm,
                west=west_info, east=east_info, gap=(total/n).fmt(),
                log_bound=t.fmt(), brightness=ratio.fmt(), coefficient_sum=(ratio/D1).fmt())
    return ratio, info


def scan(dx, dy, fixed):
    rows = [evaluate(dx, dy, k) for k in range(100, 281)]
    win = max(range(len(rows)), key=lambda k: rows[k][0].a)
    second = max(r.b for k, (r, _) in enumerate(rows) if k != win)
    need(rows[win][0].a > second, "grid winner unresolved")
    return dict(delta_B_minus_H_cm=[dx, dy], reference=rows[fixed-100][1],
                best=rows[win][1], other_upper=I.raw(second, second).fmt()[0],
                cases=len(rows), vacuous=sum(r.b <= S for r, _ in rows),
                steps=sum(2*info["N"] for _, info in rows))


if __name__ == "__main__":
    out = dict(D1=D1.fmt(), log_D2_D1=ell[1].fmt(),
               normal=scan(0, 30, 200), diagonal=scan(21, 21, 180))
    text = json.dumps(out, indent=2)+"\n"
    archive = HERE/"greedy.json"
    if archive.exists():
        need(text == archive.read_text(encoding="ascii"), "archive")
    print(text, end="")
