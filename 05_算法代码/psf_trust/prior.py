"""Prior smoothness budgets. No scene, projection, sample or observation inputs."""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial


@dataclass(frozen=True)
class Bounds:
    F: tuple  # spatial derivative bounds k=0,...,6
    G: tuple  # spatial bounds on time derivative k=0,...,5
    H: Q      # second time derivative bound
    extent: Q


def _series(*args):
    result = {}
    for poly, scale in args:
        for k,v in poly.items():
            result[k] = result.get(k,0) + scale*v
    return result


def _multiply(a,b):
    result = {}
    for (i,j),u in a.items():
        for (k,l),v in b.items():
            if i+j+k+l <= 6 and j+l <= 2:
                p = (i+k,j+l)
                result[p] = result.get(p,0) + u*v
    return result


@lru_cache(maxsize=2)
def budget(fine):
    """Majorize multivariate Taylor coefficients at every point of the domain."""
    constants = (".92","1.21","1.03",".24",".55") if fine else ("3.65","1.73","1.23",".30","1.23")
    extent,L,a,b,M = map(Q,constants)
    K,d = Q(".082"),Q(".21")
    z,w,X = {(1,0):Q(1)}, {(0,1):Q(1)}, {}
    for _ in range(6):
        sq = _multiply(X,X)
        inner = _series((X,d+M),(sq,K/2),(w,1))
        X = _series((z,L*a),(w,L*b),(sq,L*b*K/2),(_multiply(z,inner),L/60))
    material = {(0,0):Q(1)}
    power = {(0,0):Q(1)}
    for n in range(1,7):
        power = _multiply(power,X)
        m = Q(".22")*Q("1.27")**n + Q(".16")*Q("2.81")**n + Q(".08")*Q("3.43")**n
        material = _series((material,1),(power,m/factorial(n)))
    F = tuple(factorial(i)*material[i,0] for i in range(7))
    G = tuple(factorial(i)*material[i,1] for i in range(6))
    return Bounds(F,G,2*material[0,2],extent)


def check_domain():
    """Sufficient rational checks for the registered family of input generators."""
    d,c,K = map(Q,(".21",".97",".082"))
    for h,L0,L,a,b,M in ((Q("0.125"),"1.5","1.21","1.03",".24",".55"),
                          (Q(".5"),"9","1.73","1.23",".30","1.23")):
        S = budget(h<=Q(1,8)).extent
        L0,L,a,b,M = map(Q,(L0,L,a,b,M))
        # Point at the center and entire detector interval.
        height = Q(".25")*h + K*h*h/4
        center = (h/2+d*height)/(1-(d*h/2+height)/60)
        # The outer ring of positive5 lies strictly inside the detector square.
        if center + Q("6.45")*h + Q(1,2**34) >= S:
            raise ArithmeticError("screen coverage")
        Z = L0/2 + K*L0*L0 + h/40
        denom = 60*c-d*S
        # The inverse ray x=A+B z is a contraction on the full object square.
        # Component bounds preserve the pairing between slopes and curvature.
        gradient2 = max((Q(x)+L0*Q(u))**2+(Q(y)+L0*Q(v))**2 for x,y,u,v in
                        ((".19",".26","0","0"),(".22",".28",".059",".055"),
                         (".31",".08",".065",".082")))
        tests = (
            center/h+Q("6.45")+Q(1,2**34)/h <= Q("7.1"),
            60*Q("7.1")/denom+b*(9+K*324*h+Q(1,40)) < 18,
            (60*d+S)**2 + S**2 < (b*denom)**2,
            60*S/denom+b*Z < L0, b*M < 1,
            1+(d*L0+Z)/60 <= a,
            gradient2 <= M*M,
            d+Q("1.415")*S/60 <= b,
            (c-Q("1.415")*d*S/60-b*M)*L >= 1,
        )
        if not all(tests):
            raise ArithmeticError(f"inadequate prior {h} {tests}")


if __name__ == "__main__":
    check_domain()
    for fine in (False,True):
        b = budget(fine)
        print(fine,[float(x) for x in b.F],[float(x) for x in b.G],float(b.H))
