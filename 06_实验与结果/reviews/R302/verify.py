"""R302. 只用有理数重建四个世界、接触半径和排除式的有限余量。"""

from fractions import Fraction as Q
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ONE = Q(1)
out = {}


def positive(name, value):
    if type(value) not in (Q, int) or value <= 0 or name in out:
        raise ArithmeticError((name, value))
    out[name] = str(value)


def root_band(x):
    """从同一组有理端点二分，既不取浮点根，也不调用作者实现。"""
    lo, hi = ONE, 2 * ONE
    assert lo**2 < x < hi**2
    for _ in range(96):
        mid = (lo + hi) / 2
        if mid**2 < x:
            lo = mid
        else:
            hi = mid
    assert lo**2 < x <= hi**2
    return lo, hi


def depths(q):
    a, b, c, y = q
    assert min(q) > 0 and a + y == b + c
    return tuple(ONE / x for x in q)


def lower():
    a, b, t = map(Q, ("4.08", "6.13", "1.3301"))
    h, l, w = [1 / (a + i) for i in (0, 2, 4)]
    worlds = [depths(row) for row in (
        (h, h, l, l), (l, l, l, l), (l, h, l, h), (l, 2*l-w, w, l))]
    base = depths((h, 1/b, h + h/6 - 1/b, h/6))
    assert base[2] == Q(375156, 46075)
    endpoints = [(min(col), max(col)) for col in zip(*worlds)]
    assert endpoints == [(x, x + 2) for x in (a, a, a+2, a)]
    data = [x for row in worlds + [base] for x in row]
    assert max(data) == 6 * min(data) and t > 1
    for col, (s, e) in zip(zip(*worlds), endpoints):
        assert max(abs(z - (s + e)/2) for z in col) == 1
    xp, xq = [(base[i] - endpoints[i][1])**2 + t*t for i in (1, 2)]

    def contact(p, q):
        # 三角端点给逆深度 q_Y 的上界。分母和倒数的符号逐项核实。
        assert a + 2 > p and a + 4 > q
        u, v, j = 1/(a+t), 1/(a+2-p), 1/(a+4-q)
        return depths((u, v, j, v+j-u))

    p, q = Q("1.331040"), Q("1.331558")
    positive("P2_excess", p*p-xp)
    positive("Q2_excess", q*q-xq)
    gap = contact(p, q)[3] - a - (3-t)
    assert gap == Q(38089553861, 1507700671994000)
    positive("strict_gap", gap)
    (pl, ph), (ql, qh) = map(root_band, (xp, xq))
    low = contact(ph, qh)[3] - a
    action = contact(pl, ql)
    high = max(abs(z-x) for row in worlds for z, x in zip(row, action))
    assert high == action[3]-a and low <= high < low + Q(1, 10**26)
    for row in worlds:
        for z, b0, x in zip(row, base, action):
            assert (x-z)**2 <= (b0-z)**2+t**2
    # 独立区间在生成后才同旧表比对。
    ledger = json.loads((HERE.parent / "R291/checks.json").read_text(encoding="utf-8"))
    before, after = map(Q, ledger["radii"]["R291"])
    assert 3-t+gap < before < low <= high < after
    scale = 10**24
    outward = [low*scale // 1, -(-high*scale // 1)]
    assert Q(outward[0], scale) <= low <= high <= Q(outward[1], scale)
    assert outward[0] + 1 == outward[1]
    out["T_times_10pow24_outward"] = outward
    out["witness_depths"] = [list(map(str, row)) for row in worlds]


def upper():
    t, h, y, c = map(Q, ("1.38", ".85", "4.90", "6.59"))
    d, delta, B, e = 2-t, 2*t-2, 3-t, 3-2*t
    positive("joint_guard", h*h-3*e)
    positive("remaining_depth", B+h-3*d)
    positive("Y_nonpositive_w", t-2*d)
    positive("C_nonpositive_w", 1/d-1/t-1/B)
    positive("Y_first", 2*delta**2 - e*(y+2*d-t))
    positive("Y_second", 8*d*d - e*(y+2+3*d))
    for label, w in (("zero", 0), ("end", c)):
        positive("C_"+label, 4*delta*d*(w+1+d) - e*(w*w+2*t*w+4-3*d*d))

    def ratio(bound, previous=0):
        n = (1+previous)*(y+2-B)/2
        positive("rho_"+str(bound), (t-1)/(d*(1+2/n+d*(2*t-1)/n**2))-bound**2)

    ratio(Q(".55"))
    ratio(Q(".60"), Q(".55"))
    ratio(Q(".56"))
    for tag, k in (("original", Q(".60")), ("short", Q(".56"))):
        alpha = (1+k)/2

        def cap(w):
            return (w+B)/k+B+h

        for i, w in enumerate((y, y+1)):
            assert w > h and alpha*(w+2-B) > d
            margins = (7*(w-h)-2*cap(w), 6*(alpha*(w+2-B)-d)-cap(w),
                       3*(c+i)-cap(c+i))
            if i == 0:
                start = margins
            for key, x, a0 in zip(("Y_base", "Y_truth", "C_others"), margins, start):
                positive(tag+"_"+key+("_slope" if i else ""), x-a0 if i else x)

    err, k, j, v = map(Q, (".183", ".767", ".811", ".622"))
    positive("C_error_square", err**2-h*h*(2*c*c/(c+2)**4+1/(c-h)**2))
    positive("k", c/(c+2)-k)
    positive("j_truth", (c+2)/(c+4)-j)
    positive("j_base", 1-h/c-j)
    z = c/v-Q("2.5")+d
    positive("v_sign", z)
    positive("v_square", z*z-Q("0.25")-(c+d)*(c+t)/delta)
    positive("large_S", (2*k-1-err)/2-Q(1, 6))
    m0 = k+v-1-err
    assert m0 == Q(".206")
    positive("small_S", j*m0-Q(1, 6))
    positive("slope_f", k*k-Q(1, 6))
    positive("cap_b", c/v-2-c)
    positive("six_m0_vs_S0", 6*m0-(1-k+1))
    positive("six_m0_vs_shallow", 6*m0-c/(c-h))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用断言")
    lower()
    upper()
    print(json.dumps(out, sort_keys=True, indent=2))
