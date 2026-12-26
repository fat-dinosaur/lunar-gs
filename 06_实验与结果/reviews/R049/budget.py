"""Analytic amplitude checks by rational inequalities, independent of worlds.py."""
from math import factorial
from rational import Q, PI_LO, PI_HI
from bounds import exp_minus

S = 10**34
PI = Q((PI_HI*S).__ceil__(), S)
assert PI - Q(2,S) < PI_LO
R = Q("0.0003")


def sine(x):
    assert 0 <= x <= 4
    y = sum((-1)**k * x**(2*k+1) / factorial(2*k+1) for k in range(35))
    e = x**70 / factorial(70)
    return y-e, y+e


def cosine(x):
    assert 0 <= x <= 2
    y = sum((-1)**k * x**(2*k) / factorial(2*k) for k in range(35))
    e = x**69/factorial(69)
    return y-e, y+e


def transfer(w):
    assert 0 < w < 6
    a,b = exp_minus(9*w*w/32)
    l,u = sine(w/2)
    assert l > 0
    return a*l/(w/2), b*u/(w/2)


def main():
    x0 = Q(".011")
    h = transfer(PI)[0]
    small_h = transfer(PI+Q(".18"))[0]
    assert h > Q(".03965") and small_h > Q(".026")
    opp = x0/h/sine((PI-Q(2,S))/5)[0]
    same = Q("1.414214")*x0/h
    assert opp < Q(".473") and same < Q(".393")
    assert R**2*(1+Q("1.09")**2) < (Q(".018")*small_h)**2
    print("wide upper main components", float(opp), float(same), "sidebands < .018")
    assert Q(".473") + Q(".018") + Q(".001") < Q(".5")
    # Verify that the shifted-side amplitude uses the smaller coefficient
    # for the higher positive frequency in the fixed-field witness.
    t = Q(1,8)
    tan_lo = sine(t)[0]/cosine(t)[1]
    tan_hi = sine(t)[1]/cosine(t)[0]
    total = Q(".014")/h + Q(".0015")*((1-tan_lo)/transfer(PI+Q(".5"))[0] +
                                      (1+tan_hi)/transfer(PI-Q(".5"))[0]) + Q(".001")
    print("fixed-field budget upper", float(total))
    assert total < Q(".474")
    for w,a,d,cap in [(Q("1.57"),Q(".44"),Q(".3999"),Q(".470")),
                      (Q("2.51"),Q(".38"),Q(".39"),Q(".458"))]:
        # Covers every d' between d and .4 by monotonicity.
        lo,hi = transfer(w)
        amp = a*hi*sine(w*(Q(".4")-d)/2)[1]/sine((PI-Q(2,S))*d)[0]
        tri = a+amp*(1/lo+1/transfer(2*PI-w)[0])+Q(".001")
        assert tri < cap
        gy = a*lo*sine(w)[0]
        gz = gy*cosine(w*Q(".4"))[0]
        print("neighbor d_min, uniform budget upper, gradient lower",float(d),float(tri),float(gy),float(gz))


if __name__ == "__main__":
    main()
