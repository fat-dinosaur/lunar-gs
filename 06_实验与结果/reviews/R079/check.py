"""Independent R079 finite checks. All inputs synthetic, no package from other reviews."""
from mpmath import mp
import json

mp.dps=90
tol=mp.mpf("1e-15")


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def slices():
    # Include signed, zero, diagonal, almost cancelling and opposing-parity indices.
    indices=list(range(-6,7))+[-91,91,-127,127,128,-128,1001,-1001]
    err=mp.zero
    minratio=mp.inf
    u0=mp.mpf("0.25")
    h=mp.mpf("0.01")
    for k in range(1,2501):
        # R075 real-frequency kernel. The proof is uniform, this check is finite.
        a,b=h*k,u0*k
        T=2*(mp.si(b)-mp.si(a)-(mp.cos(a)-mp.cos(b))/b)/mp.pi
        minratio=min(minratio,(1-abs(T))/min(1,a))
    check(minratio>mp.mpf("0.09"),"kernel gap")
    u=mp.mpf(".109")
    for n in indices:
        for m in indices:
            k=n+(-1)**(n+m)*m
            def pair(s,lam):
                p=mp.sin(n*(mp.pi-s))*mp.cos(m*lam*u)
                r=mp.cos(n*u)*mp.sin(m*(mp.pi-lam*s))
                return p+r
            for lam in (1,mp.mpf("1.375"),2):
                wanted=(-1)**(n+1)*mp.sin((n+(-1)**(n+m)*lam*m)*u)
                err=max(err,abs(pair(u,lam)-wanted))
            for s in (-u,-u/4,mp.zero,u/3,u):
                check(abs(pair(s,1))<=2*min(1,abs(k)*u)+tol,"joint slice")
    check(err<tol,"slope signs")
    return dict(index_pairs=len(indices)**2, slope_error=mp.nstr(err,10),
                min_T_gap_ratio=mp.nstr(minratio,10))


def plane(B):
    # Include boundary atoms, positive and negative slopes and endpoint t.
    atoms=[(B,0,mp.mpf(".11")),(0,-B,mp.mpf("-.17")),
           (3*B/5,4*B/5,mp.mpf(".32")),(4*B/5,-3*B/5,mp.mpf("-.4"))]
    err=mp.zero
    lo=mp.inf
    dirs=[(1,0),(0,-1),(1/mp.sqrt(2),1/mp.sqrt(2)),(mp.mpf(".8"),mp.mpf("-.6"))]
    for vx,vy in dirs:
        for t in (mp.mpf(".5"),mp.mpf(".003")):
            for x,y,r in atoms:
                w=vx*x+vy*y
                u=t*w
                if abs(u)<mp.mpf("1e-85"):
                    # Exact removable value used in the zero component test.
                    w=u=mp.zero
                p=mp.j*w/2+w*mp.tan(u/2)/2
                k=(u/mp.sin(u)-1)/(2*t*t) if u else mp.zero
                # Apply the multiplier identity to each of F and G separately.
                for f,g in [(1,0),(0,1)]:
                    U=f-g
                    V=f*mp.exp(mp.j*u)-g*mp.exp(-mp.j*u)
                    out=p*U+(mp.mpf(".5")+t*t*k)*(V-U)/t
                    err=max(err,abs(out-mp.j*w*f))
                for n,m in [(-5,2),(0,0),(1,-2),(1,1),(2,-3)]:
                    s=n*x+m*y
                    diff=(mp.sin(s+u)+mp.sin(s-u)
                          -mp.tan(u/2)*(mp.cos(s+u)-mp.cos(s-u)))
                    err=max(err,abs(r*(diff-2*mp.sin(s))))
                    # SMALL_T antiderivative, a single Fourier component.
                    # This checks algebra only; Schwartz decay needs a smooth density.
                    height=n*vx+m*vy
                    def S(a):
                        if not w:
                            return 2*(height+a)*mp.cos(s)/t
                        return mp.cot(u/2)*(mp.sin(s+w*a)-mp.sin(s-height*w))
                    actual=S(t)-mp.cos(s+u)-S(-t)-mp.cos(s-u)
                    err=max(err,abs(actual-2*mp.cos(s)))
                H=mp.exp(-9*(x*x+y*y)/32)*mp.sinc(x/2)*mp.sinc(y/2)
                lo=min(lo,H)
    check(err<tol and lo>0,"polar phase or multiplier")
    return dict(B_pi=mp.nstr(B/mp.pi,5),error=mp.nstr(err,10))


def interpolate(B,R):
    # Two arbitrary real lists, no imposed parity, normalized epsilon=1.
    rows=[[mp.mpf(((11*n*n+5*n*j+17*n+3*j)%31)-15)/8
           for n in range(-R,R+1)] for j in (1,2)]
    L=mp.sin(B/2)**2
    data=[]
    for row in rows:
        even=[(row[R+n]+row[R-n])/2 for n in range(R+1)]
        odd=[(row[R+n]-row[R-n])/2 for n in range(R+1)]
        alpha=[mp.zero]*(R+1)
        beta=[mp.zero]*R
        # Independent full-period extraction by exact trigonometric quadrature.
        N=2*R+3
        for j in range(N):
            x=2*mp.pi*j/N
            s=(mp.cos(x)-1+L)/L
            ge=even[0]+2*mp.fsum(even[n]*mp.cos(n*x) for n in range(1,R+1))
            go=2*mp.fsum(odd[n]*mp.sin(n*x) for n in range(1,R+1))
            a,b=-mp.one,mp.one
            for k in range(R+1):
                alpha[k]+=ge*b/N
                if k<R:
                    beta[k]+=go*mp.sin(x)*b/N
                a,b=b,2*s*b-a
        data.append((alpha,beta))
    err=mp.zero
    for t in (mp.mpf(".5"),mp.mpf(".003")):
        terms=[]
        M=2*R+5
        for j in range(M):
            phi=(j+mp.mpf(".5"))*mp.pi/M
            r=mp.sin(phi/2)
            b=mp.sqrt(1-L*r*r)
            x=2*mp.asin(mp.sqrt(L)*r)
            basis=[2*mp.cos((R+1)*phi)*mp.sin((k-R-mp.mpf(".5"))*phi)
                   for k in range(R+1)]
            D,E=[(2*r*mp.fdot(alpha,basis)
                  -mp.j*mp.fdot(beta,basis[:-1])/(mp.sqrt(L)*b))/M
                 for alpha,beta in data]
            H=mp.exp(-9*x*x/32)*mp.sinc(x/2)
            den=2*mp.j*mp.sin(t*x)*H
            f=(E-mp.exp(-mp.j*t*x)*D)/den
            g=(E-mp.exp(mp.j*t*x)*D)/den
            terms.append((x,H,f,g))
        for n in range(-R,R+1):
            for j,s in enumerate([mp.zero,t]):
                # Reconstruct physical shifts directly from signed perturbations.
                val=mp.fsum(H*mp.re(f*mp.exp(mp.j*(n+s)*x)-
                                    g*mp.exp(mp.j*(n-s)*x))
                            for x,H,f,g in terms)
                err=max(err,abs(val-rows[j][R+n]))
    check(err<tol,"R076 interpolation")
    return dict(B_pi=mp.nstr(B/mp.pi,5),R=R,error=mp.nstr(err,10))


if __name__=="__main__":
    bands=[mp.pi*f/8 for f in (2,4,7)]
    out={"slices":slices(),"disk":[plane(B) for B in bands],
         "signed_corrections":[interpolate(B,r) for B in bands for r in (7,16)]}
    print(json.dumps(out,indent=2))
