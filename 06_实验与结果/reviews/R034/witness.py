"""主分支有限扰动的实数包络。只导入本审查的代数定义，禁止用 -O。"""
from fractions import Fraction as F
from pathlib import Path
from outward import rounded as I, Interval, Jet, ZERO, SCALE
from projection import kernels


def coefficients():
    power = [0, F(3, 2), 0, -6]
    for _ in range(11):
        yield [I(F(a, i+1)) for i, a in enumerate(power)]
        change = [F(0)]*(len(power)+3)
        for i, a in enumerate(power):
            change[i] += F(a, 2)
            change[i+1] += F(3*a, 2)
            change[i+3] -= 2*a
        power = change


POLYS = tuple(coefficients())


def poly(y, coeff):
    value = ZERO
    for a in reversed(coeff):
        value = (a+value)*y
    return value


def physical(s, width, m):
    r = (1+s*s).sqrt()
    pieces = 8
    bound = ZERO
    for i in range(pieces):
        p = I(F(i, pieces)-F(1, 2), F(i+1, pieces)-F(1, 2))
        ell = 30*r-s*p/r
        assert ell.l > 37*SCALE and ell.r < 41*SCALE

        def root(q):
            y = I(-.404, .404)
            for _ in range(6):
                b = .5+y*(1.5-2*y*y)
                b = Interval(max(0, b.l), min(SCALE, b.r))
                y = q*(30-m*b)/ell
                assert max(-y.l, y.r) < I(.404).r
            return y

        lo, hi = root(-width), root(width)
        power = I(1)
        inner = ZERO
        for n in range(1, 11):
            inner += n*power*(poly(hi, POLYS[n])-poly(lo, POLYS[n]))
            power *= m/30
        bound += .7*ell*inner/(1800*width)
    return bound/pieces + I(-1e-15, 1e-15)  # 包络 -P'(m)


def render(slope, phase, heights):
    stack = sorted(kernels(Jet(slope), Jet(phase), Jet(heights, 1), ar=Jet),
                   key=lambda t: t[0].v.l)
    gap = min(b[0].v.l-a[0].v.r for a, b in zip(stack, stack[1:]))
    assert gap > 0, "order"
    count = 0
    black, t = Jet(0), Jet(1)
    for _, idx, alpha, _ in reversed(stack):
        if Jet.emits(alpha):
            count += 1
            color = .9 if idx < 41 else .2
            black += alpha*(color-black)
            t *= 1-alpha
    assert t.v.l > SCALE//10000
    return black, t, len(stack), count


def angle_bound(j1, j2, a1, a2):
    dot = j1*a1+j2*a2
    jsq = j1*j1+j2*j2
    gamma = dot/jsq
    assert gamma.l > I(.01).r and (gamma*.004).r < I(.0002).l
    det = (j1*a2-j2*a1)/((a1*a1+a2*a2)*jsq).sqrt()
    sine = det.upper().hull(-det.lower()).upper()
    spread = ((j1.width()*j1.width()+j2.width()*j2.width())/jsq).sqrt()
    loss = (sine+spread)*(sine+spread)
    q = 1+gamma*min((a1.lower()/a1.upper(), a2.lower()/a2.upper()), key=lambda x:x.l)
    assert loss.r < I(.25).l and (q*q).l > I(1.01).r, (loss, q)
    return gamma, loss.upper(), (q*q).lower()


def run():
    rows = []
    phase = I(.1699, .1701)
    width = I(.4999, .5001)
    ratios, slopes, ref, means = [], [], [], []
    for s in (I(.749999, .750001), I(-.900001, -.899999)):
        a = physical(s, width, I(.36, .38))
        assert a.l > I(.0001).r
        p0 = .55-.37*physical(s, width, I(0, .37))
        black, t, candidates, active = render(s, phase, I(.3698, .3702))
        # 相邻闭区间重叠。每段内部的严格次序、图块和门限约束
        # 使拼接后整段的身份、排序也不变。
        for i in range(-10, 11):
            sub = I(F(3700+4*i-2, 10000), F(3700+4*i+2, 10000))
            assert render(s, phase, sub)[2:] == (candidates, active)
        c, u, _, _ = render(s, phase, I(.37))
        g = (p0-c.v)/u.v
        assert I(.05).r < g.l <= g.r < I(.95).l
        # 在允许的全部固定背景范围控制雅可比
        j = black.d+t.d*I(.05, .95)
        assert j.l > I(.005).r
        # 另测名义相机、相位处的标定不再改变时的较小盒。
        center = I(.75 if s.l > 0 else -.9)
        base, base_t, _, _ = render(center+I(-1e-11, 1e-11), I(.169999999, .170000001), I(.37))
        drift = base.v.width()+.95*base_t.v.width()+I(2e-8)
        assert drift.r < I(1e-7).l
        slopes.append(j)
        ratios.append(a)
        ref.append(p0)
        means.append(width*width*I(29.62, 30)*I(29.62, 30)/(3*(900*(1+s*s)-s*s/(4*(1+s*s)))))
        rows.append(f"s={s} tile={candidates} active={active} B={c.v} T={u.v} "
                    f"g={g} dB={black.d} dT={t.d} J={j} -P'={a} P0={p0} drift_bound={drift}")
    gamma, loss, q = angle_bound(*slopes, *ratios)
    rows.append(f"-step/tau={gamma} L_max={loss} Q_min={q}")
    gamma, loss, q = angle_bound(*slopes, *(a+I(-.00005, .00005) for a in ratios))
    rows.append(f"fixed -step/tau={gamma} L_max={loss} Q_min={q}")
    # 另一个连续纹理，在两个起点均给出相同传感器读数
    B = 2*(ref[0]-ref[1])/(means[0]-means[1])
    A = 2*ref[0]-1.1-B*means[0]
    assert max(-A.l, A.r) < I(.05).l and max(-B.l, B.r) < I(.1).l
    alt = ratios[0].hull(ratios[1]) + B*I(-.012, 0)
    assert alt.l > 0
    rows.append(f"Ey2={means} A={A} B={B} reversed_P'={alt}")
    return "\n".join(rows)+"\n"


if __name__ == "__main__":
    assert __debug__
    result = run()
    print(result, end="")
    output = Path(__file__).with_name("bounds.txt")
    if output.exists():
        assert output.read_text(encoding="utf-8") == result
    else:
        output.write_text(result, encoding="utf-8", newline="\n")
