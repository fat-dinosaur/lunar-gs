"""R184. Rational geometry checks and a separate, explicitly floating Lambert illustration."""
from fractions import Fraction as F
from itertools import product
from math import dist, exp, hypot, isqrt, log, sqrt
from functools import lru_cache
from optics import CAM, S, central, need
from rank import AXES, profile


def exact_checks():
    residuals = [[x*c.a[0]+y*c.a[1]+z for x, y, z in view["J"]]
                 for view, c in zip(central, CAM)]
    need(all(0 < abs(v) < F("2e-8") for row in residuals for v in row), "J")
    r = [[a/(1-c.a[0]/16) for a in c.a] for c in CAM]
    Q = [u-v for u, v in zip(*r)]
    sq = sum(v*v for v in Q)
    cross = -Q[1]*r[0][0]+Q[0]*r[0][1]
    need(Q[1] < 0 and Q[1]**2 > F(".048")**2*sq, "w_E")
    need(cross**2 < F(".005")**2*sq and sq > F(".78")**2, "Q")
    need(max(sum(x*x for x in row) for row in r) < F(".43")**2, "r")
    s1, s2 = (view["s"] for view in central)
    for north in (-F(".038"), F(".038")):
        det = s1[0]*(s2[2]-s2[1]*north)-s2[0]*(s1[2]-s1[1]*north)
        need(det > F(".020"), "derivative sign before normalization")
    need(F(".048") > F(".005")*F(".038"), "three tau")
    for c in CAM:
        # Lambert incidence at tilt plus either perturbation.
        need(1000*c.sun[2] > (63+38)*S and 1000*c.view[2] > (63+38)*S, "incidence")
    s, v = CAM[0].sun, CAM[0].view
    need(430*S < s[0]*1000 < 433*S-1000 and abs(s[1])*1000 < 711*S-1000
         and 5547*S < s[2]*10000 < 5550*S-10000, "sun1")
    need(abs(v[0])*1000 < 357*S-1000 and abs(v[1])*1000 < 22*S-1000
         and 934*S < v[2]*1000 < 935*S-1000, "view1")
    need(2*F(".35")**2 < F(".50")**2, "box radius")
    u = F("21.32")**2/2048
    need(1-u+u**2/2-u**3/6 > F(".80") and
         1+u+u*u/2+u**3/6 > 1/F(".802"), "exp")
    pe, pn = F(".0335"), F(".0026")
    need(2*F("21.32")*F(".802")/1024 < pe and 2*F("1.32")/1024 < pn, "p")
    need(F(".5547")-F(".433")*pe-F(".711")*pn > F(".538") and
         F(".555") +F(".433")*pe+F(".711")*pn < F(".60"), "i")
    need(F(".935")+F(".357")*pe+F(".022")*pn < F(".948"), "em")
    need(2*F(".43")*F(".8")*2*F("18.68")/1024 > F(".025"), "delta lower")
    need(2*F(".433")*pe < F(".0291"), "delta upper")
    need(F(".948")/(F(".538")*(F(".538")+F(".948"))) < F("1.19")
         and F("1.19")*F(".0291") < F(".0347"), "LS upper")
    need(F(".88")/(F(".60")*(F(".60")+F(".88"))) > F(".90")
         and 2*F(".025")/F(".60") > F(".083"), "separation")


    # Same-material confusion at four logged LS readings, even with unit exposure.
    # alpha = v_u/[2048(s_u+v_u)] cancels the east emission term to first order.
    small_pn = F(".0008")
    need(2*(F(".35")+2*F(".024"))/1024 < small_pn, "north sign example")
    su, d = F(".5547"), F(".5547") + F(".934")
    di, de = F(".433")*pe+F(".711")*small_pn, F(".357")*pe+F(".022")*small_pn
    u, v = F(".028"), F(".019")
    need(di/su < u and (di+de)/d < v, "log ratios")
    error = (F(".935")*di/(su*d) + F(".022")*small_pn/d
             + F(".935")*F(".82")**2/(2048*d)
             + u*u/(2*(1-u)) + v*v/(2*(1-v)))
    need(error < F(".017874"), "same material")
    print("same material LS bound, rounded up in 1e-8", -(-error*10**8//1))

    pts = [p for ax in AXES for p in product(ax, repeat=2)]
    levels = [profile(*p) for p in pts]
    margin = min(abs(16*z % S-S//2) for z in levels)-16*10**8
    need(margin*1000 > 8*S, "millimetre perturbation")
    err = [2*z+((16*z+S//2)//S)*(S//8) for z in levels]
    rm = isqrt(sum(t*t for t in err)//len(err))
    need(1644875*S < (rm-2*10**8)*10**6 and (rm+2*10**8+1)*10**6 < 1644876*S,
         "RMSE")
    need(max(err) == 4*S, "centre")
    print("rational checks passed, displayed approximations:")
    print("J slope residuals", [[float(x) for x in row] for row in residuals])
    print("Q", list(map(float, Q)), "w_E", -float(Q[1])/sqrt(sq),
          "w.r1", float(cross)/sqrt(sq), "RMSE", rm/S, "height slack m", margin/(8*S))


def illustration():
    # Diagnostic only. The infinite series and the strict inequality are proved separately.
    r = [[float(a/(1-c.a[0]/16)) for a in c.a] for c in CAM]
    suns = [[x/S for x in c.sun] for c in CAM]
    q = tuple(a-b for a, b in zip(*r))
    w = -q[1]/hypot(*q), q[0]/hypot(*q)
    tilt = (1/16, 0.)
    def H(x):
        return 6 + 2*exp(-(x[0]*x[0]+x[1]*x[1])/2048)
    def add(x, y, a):
        return x[0]+a*y[0], x[1]+a*y[1]
    def L(j, p):
        a, b, c = suns[j]
        return (c-a*p[0]-b*p[1])/hypot(1., *p)
    def X(j, u):
        x = u
        for _ in range(14):
            x = add(u, r[j], H(x))
        need(dist(u, add(x, r[j], -H(x))) < 5.e-12, "inverse")
        return x
    def surface(x):
        return add(tilt, x, -(H(x)-6)/1024)
    @lru_cache(None)
    def flat_material(u):
        f = .006*(w[0]*u[0]+w[1]*u[1])
        for _ in range(160):
            x = X(0, u)
            p = surface(x)
            f -= log(L(1, p)*L(0, tilt)/(L(0, p)*L(1, tilt)))
            u = add(u, q, H(x))
        return .3*exp(f)
    def pair(j, u, x):
        p = surface(x)
        gt = flat_material(u)*L(j, tilt)
        real = flat_material(add(x, r[0], -H(x)))*L(0, tilt)*L(j, p)/L(0, p)
        return gt, real
    for ax in AXES:
        errors, values = [], []
        for j in (0, 1):
            samples = []
            for x in product(ax, repeat=2):
                u = add(x, r[j], -H(x))
                off, on = pair(j, u, x)
                a, b = pair(j, x, X(j, x))
                errors.extend((abs(off-on), abs(a-b)))
                samples.append(on)
            mean = sum(samples)/len(samples)
            values.append([s-mean for s in samples])
        p, t = values
        corr = sum(x*y for x, y in zip(p, t))/(hypot(*p)*hypot(*t))
        print("floating only: axis", len(ax), "max ray mismatch", max(errors),
              "corr at true", corr)


if __name__ == "__main__":
    exact_checks()
    illustration()
