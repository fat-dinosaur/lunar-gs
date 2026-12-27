"""Binary64 diagnostics only. No bound relies on a sample minimum."""
from math import exp, sqrt, log
from pathlib import Path
import runpy
C = runpy.run_path(str(Path(__file__).resolve().parents[1]/"R213"/"cycles.py"))
def vec(key):
    return tuple(q.a/C["S"] for q in C[key])
a1,a2,a3,s1,s2,v1,v2,v3,e = map(vec,"a1 a2 a3 s1 s2 v1 v2 v3 e".split())
d = 0.5*C["D"].a/C["S"]


def terms(side, r, y, h):
    n = s1[1]+77*(h-s1[2])/63
    t = (-sqrt(1-h*h-n*n), n, h)
    q = 31*side+r
    w = (q*e[0]-y*e[1],q*e[1]+y*e[0])
    for j,(a,s,v) in enumerate(((a1,s1,v1),(a2,s2,v2))):
        cam = a if side<0 else a3
        z = 1.
        for _ in range(10):
            x,b = (w[k]+cam[k]*z for k in (0,1))
            z = 2*exp(-(x*x+b*b)/2048)
        def f(l):
            return l[2]+(x*l[0]+b*l[1])*z/1024
        det = (1+(a[0]*x+a[1]*b)*z/1024)/(1+(a3[0]*x+a3[1]*b)*z/1024)
        R = f(t)/f(s)
        H = (R,R*(f(s)+f(v))/(f(t)+f(v3)))
        P = (h/s[2],h*(s[2]+v[2])/(s[2]*(h+v3[2])))
        beta = min(H)/max(P)/det if side<0 else min(P)/max(H)*det
        shift = side*(2*j-1)*d*z
        yield beta,shift


def scan(side,y,h):
    alphas = [-.0135,0,.0135]
    best = [(100,0)]*3
    for k in range(-999,1000):
        r = k/100
        pair = [(b*max(0,1-u*(2*r+u)/(100-r*r))**2/2,u)
                for b,u in terms(side,r,y,h)]
        for i,alpha in enumerate(alphas):
            best[i] = min(best[i],(log(sum(b*exp(alpha*u) for b,u in pair)),r))
    return best


if __name__ == "__main__":
    for h in (.489,C["locks"][0].a/C["S"]):
        for side in (-1,1):
            print(h,side,"center",list(terms(side,0,0,h)))
            for y in (-.5,0,.5):
                print(y,scan(side,y,h))
