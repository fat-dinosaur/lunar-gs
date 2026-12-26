"""R073. Direct synthesis of the two simultaneous optical corrections in FULL.md."""
from mpmath import mp
import json
mp.dps = 95


def run(b,t,r):
    h = mp.cos(b/2)
    q = mp.tan(b/4)**2
    eps, L = q**r, 1-h*h
    K = int(mp.floor(mp.root(r,4)))
    odd, even, head = [[mp.zero]*(r+1) for i in range(3)]
    for j in range(r+1):
        x = mp.pi*(j+mp.mpf(".5"))/(r+1)
        s = (mp.cos(x)+L-1)/L
        value = 1+2*mp.fsum((-1)**l*mp.cos(l*x) for l in range(1,K+1))
        a,w = mp.zero,mp.one
        for l in range(r+1):
            # W_l(s) = 1 + 2 sum T_j(s). W_-1 = -1.
            if l == 0:
                a = -mp.one
            z = w*eps/(r+1)
            odd[l]+=z*(1-mp.cos(x))
            even[l]-=z
            head[l]+=z*value
            a,w = w,2*s*w-a
    M = r*3+31
    terms=[]
    budget=mp.zero
    for j in range(M):
        phi=mp.pi*(j+mp.mpf(".5"))/M
        x=2*mp.asin(mp.sqrt(L)*mp.sin(phi/2))
        basis=[mp.sin((l+mp.mpf(".5"))*phi) for l in range(r+1)]
        m=mp.fdot(odd[:-1],basis[:-1])/(M*mp.sqrt(L)*mp.cos(x/2))
        p=2*mp.sin(phi/2)*mp.fdot(even,basis)/M
        k=2*mp.sin(phi/2)*mp.fdot(head,basis)/M
        c=mp.cot(t*x)*m
        s=(k-p*mp.cos(t*x))/mp.sin(t*x)
        H=mp.exp(-9*x*x/32)*mp.sinc(x/2)
        budget+=max(mp.hypot(c+p,s+m),mp.hypot(c-p,s-m))/H
        terms.append((x,c,p,s,m))
    mismatch=mp.zero
    for n in range(r+1):
        d=e=dn=en=mp.zero
        for x,c,p,s,m in terms:
            cos,sin=mp.cos_sin(n*x)
            cp,sp=mp.cos_sin((n+t)*x)
            cm,sm=mp.cos_sin((n-t)*x)
            d+=2*(p*cos+m*sin)
            dn+=2*(p*cos-m*sin)
            en+=(c+p)*cm-(s+m)*sm-(c-p)*cp+(s-m)*sp
            e+=(c+p)*cp+(s+m)*sp-(c-p)*cm-(s-m)*sm
        wanted_d=-1 if n==0 else (-1)**(n-1)
        wanted_e=(-1)**n if n<=K else 0
        wanted_dn=-1 if n==0 else -wanted_d
        mismatch=max(mismatch,abs(d/(2*eps)-wanted_d),abs(e/(2*eps)-wanted_e),
                     abs(dn/(2*eps)-wanted_dn),abs(en/(2*eps)-wanted_e))
    if mismatch>mp.mpf("1e-15"):
        raise ArithmeticError("shift synthesis mismatch")
    return {"B_pi":mp.nstr(b/mp.pi,5),"t":mp.nstr(t,5),"R":r,"K":K,
            "relative_mismatch":mp.nstr(mismatch,6),
            "sufficient_radiance_radius":mp.nstr(budget,9),
            "raw_triangle_below_half":bool(budget<mp.mpf(".5")), "scaled_triangle_below_half":bool(budget/16<mp.mpf(".5"))}


if __name__=="__main__":
    print(json.dumps([run(b*mp.pi,t,r) for b in (mp.mpf(".5"),mp.mpf(".875"))
                      for t in (mp.mpf(".25"),mp.mpf(".5")) for r in (8,16,32)],indent=2))
