"""Finite tent-chain certificate, rational arithmetic only (Python 3.12)."""
from fractions import Fraction as F
from math import comb

S = F(13, 20)
C = F("0.024310")
P = [F(0), F("0.49576546"), -F("0.13969097"), -F("0.03956996")]
EDGE = P[1] + P[3] / 4
N = 5


def coefficients(high):
    # U = 1 + f(x) + f(y), potential p(t) uses t-1/2.
    f = [0, S, -S/2] if high else [0, 0, S/2]
    p = [sum(P[k]*comb(k,j)*(-F(1,2))**(k-j) for k in range(j,4))
         for j in range(4)]
    a = [[F(0)]*(N+1) for _ in range(N+1)]
    for i,j,v in ([(0,0,1)] + [(m,0,u) for m,u in enumerate(f)]
                  + [(0,m,u) for m,u in enumerate(f)]):
        a[i][j] += C*v
        for k,t in enumerate(p):
            a[i][j+k] += v*t
            a[i+k][j] -= v*t
    a[1][0] += S
    a[0][1] -= S
    # Power basis to tensor-product Bernstein basis on the unit square.
    w = [[F(comb(i,r),comb(N,r)) for r in range(i+1)] for i in range(N+1)]
    return [[sum(a[r][s]*w[i][r]*w[j][s] for r in range(i+1)
                 for s in range(j+1)) for j in range(N+1)] for i in range(N+1)]


def halves(row):
    l, r = [], []
    while row:
        l.append(row[0])
        r.append(row[-1])
        row = [(a+b)/2 for a,b in zip(row,row[1:])]
    return l, r[::-1]


def certify(m, depth=0):
    smallest = min(map(min,m))
    if smallest > 0:
        return 1, depth, smallest
    if depth >= 22 or min(m[0][0],m[0][-1],m[-1][0],m[-1][-1]) <= 0:
        raise ArithmeticError("failed strict lower bound")
    children = []
    for u in zip(*(halves(row) for row in m)):
        for v in zip(*(halves(col) for col in zip(*u))):
            children.append(certify(v,depth+1))
    return sum(a for a,b,c in children), max(b for a,b,c in children), min(c for a,b,c in children)


def box_rate(steps, h):
    a, b = S*h, S*h/(1+S)
    # log(1+a) >= a-a^2/2 ; log(1-b) >= -b-b^2/(2(1-b)).
    return (((steps+1)//2)*(a-a*a/2) - (steps//2)*(b+b*b/(2*(1-b))))/(steps*h)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert P[1]+P[2]+3*P[3]/4 > 0 and EDGE < F("0.486")
    for high in (False, True):
        cells, depth, lower = certify(coefficients(high))
        print("upper U" if high else "lower U", cells, depth, lower)
    x,y = F("0.134"),F("0.700")
    u = 1+S*(x*x+y*y)/2
    v = 2+S*(x+y)-u
    witness = S*(y-x)*(1/u-1/v)/2
    assert F("0.024299") < witness < C
    print("period-two rate",witness,"upper",C,"edge",EDGE)
    big, small = F("1.47775"), F("1.0560625")
    t = (big-small)/(big+small)
    hi = big+small-1-((big-1)**2+(small-1)**2)/(2*S)
    residual = 2*(t+t**3/3+t**5/5)-(big-small)/hi
    assert residual > F("0.02495")
    print("log potential misses proposed bound", float(residual))
    for steps,h in [(133,F(1,60)),(250,F(1,32))]:
        bound = C+EDGE/steps
        ratio = box_rate(steps,h)/bound
        assert ratio > F(9,2)
        print("boxes / tents at least",steps,h,ratio,float(ratio))


if __name__ == "__main__":
    main()
