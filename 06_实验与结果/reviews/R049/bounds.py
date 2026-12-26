"""Independent rational recheck of the printed upper bounds. Only P is taken as data."""
import ast
import json
from pathlib import Path
from rational import Q, ERROR, HALF, PI_HI, SIGMA, cdf, kernel, product, inverse, dot, bracket
from sharp import parity

SOURCE = Path(__file__).resolve().parents[3]/"01_基础知识/psf_obstruction"
REF = json.loads((SOURCE/"checks.json").read_text(encoding="utf-8"))
P = next(ast.literal_eval(stmt.value) for stmt in ast.parse((SOURCE/"joint.py").read_text(
    encoding="utf-8")).body if isinstance(stmt,ast.Assign) and getattr(stmt.targets[0],"id",None) == "P")


def single(m):
    j = list(range(-m,m+1))
    k = [kernel(i) for i in range(3)]
    assert (k[1]-ERROR > 4*(k[2]+ERROR)
            and k[0]-2*k[1]+2*k[2] - (1-k[0]-2*k[1]-2*k[2]) - 10*ERROR > Q(1,16))
    w = product(inverse([[kernel(x-y) for y in j] for x in j]), [kernel(x-HALF) for x in j])
    def integral(a):
        # Integrate the piecewise sign directly over its intervals.
        cuts = [0] + [cdf(i-a) for i in j] + [1]
        return sum(parity(m+k+1)*(hi-lo) for k,(lo,hi) in enumerate(zip(cuts,cuts[1:])))
    value = integral(HALF)-dot(w,[integral(i) for i in j])
    norm = sum(map(abs,w))
    dr = 16*len(j)*ERROR*(1+norm)
    hi = value+dr+2*len(j)*ERROR*(1+norm)
    noise = 2*(1+norm+dr)
    ref = REF["bounds"][str(m)]
    assert hi <= Q(ref["contrast_upper"]) and noise <= Q(ref["epsilon_factor"])
    print("single",m,bracket(hi,True,15),bracket(noise,True,15))


def combined(m, s):
    den = 10**7
    n = 256
    coeff = []
    for j,p in zip(range(-m,m+1),P[m,s],strict=True):
        coeff.extend([p, s*(den*(int(j==0)-int(j==1))-p)])
    span = 2*m+HALF+26
    size = int(span*n)
    # Kernel values fixed to 40 decimals. Absolute error < 2e-40.
    vals = [round(kernel(Q(i,n))*10**40) for i in range(13*n+1)]
    vals += [0]*(size-len(vals)+1)
    def q(i):
        return abs(sum(c*vals[abs(i-13*n-k*(n//2))] for k,c in enumerate(coeff)))
    acc = q(0)+q(size)+2*sum(q(i) for i in range(1,size))
    l1 = Q(sum(map(abs,coeff)),den)
    # Same trapezoid argument but independent tabulation and conversion.
    trap = Q(acc,2*n*den*10**40)
    upper = (trap+l1*(Q(4,9*n*n)+span*2*ERROR+Q(1,10**54)))/2
    ref = REF["joint"][f"{m}/{s:+d}"]
    assert upper <= Q(ref["upper_mean"]) and l1 == Q(ref["epsilon_factor"])
    print("combined",m,s,bracket(upper,True,15),bracket(l1,True,8))


def exp_minus(x):
    # Invert a finite positive series with a geometric tail enclosure.
    term = total = Q(1)
    for k in range(1,100):
        term *= x/k
        total += term
    assert x/100 <= HALF
    return 1/(total+term), 1/total


def central():
    c = {Q(0):Q("-1.34"), HALF:Q(1), -HALF:Q(1), Q(1):Q("-.37"),
         Q(-1):Q("-.37"), Q(2):Q(".04"), Q(-2):Q(".04")}
    total = Q()
    for x,a in c.items():
        for y,b in c.items():
            lo,hi = exp_minus((x-y)**2/(4*SIGMA**2))
            total += a*b*(1+SIGMA**2/2+((x+y)/2)**2)*(hi if a*b>0 else lo)
    # Avoid approximating sqrt(pi) altogether.
    assert 0 < PI_HI*total**2/(4*SIGMA**2) < Q(".059")**4
    print("cross-two-step", Q(".059"), "certified")


def square(x):
    # For the sign(cos(pi t)) square wave at x in [0,1/2].
    v = sum(parity(k)*(cdf(k+HALF-x)-cdf(k-HALF-x)) for k in range(-14,15))
    r = 58*ERROR+Q(1,10**54)
    return v-r,v+r


def main():
    for m in (1,2,4,8,12,16):
        single(m)
    for m,s in P:
        combined(m,s)
    central()
    for x in (Q(0),Q(1,4),Q(3,10)):
        lo,hi = square(x)
        print("square",x,bracket(lo,False,21),bracket(hi,True,21))
        if not x:
            a,b = map(Q,REF["bounds"]["square_limit"])
            assert a < lo < hi < b


if __name__ == "__main__":
    main()
