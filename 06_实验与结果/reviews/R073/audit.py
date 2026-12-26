"""R073. Independent high-precision diagnostics; no import of the proposed proof."""
from mpmath import mp
import json
mp.dps = 115


def check(x):
    if not x:
        raise ArithmeticError("R073 audit failed")


def fmt(x):
    return mp.nstr(x, 12)


def series(b):
    L, h, q = mp.sin(b/2)**2, mp.cos(b/2), mp.tan(b/4)**2
    n = 64
    # Midpoint cosine projection of arccos(xi)/sqrt(1-xi^2) on the frequency arc.
    M = n+int(mp.ceil(120*mp.log(10)/(-2*mp.log(q))))
    sums = [[] for _ in range(n+1)]
    for j in range(M):
        z = mp.cos((j+mp.mpf(".5"))*mp.pi/M)
        x = 2*mp.asin(mp.sqrt(L*(1+z)/2))
        g = x/mp.sin(x)/M
        t, u = mp.one, z
        for k in range(n+1):
            sums[k].append(t*g)
            t,u = u,2*z*u-t
    c = [mp.fsum(col)*(2 if k else 1) for k,col in enumerate(sums)]
    # Finite exact trigonometric quadrature, degree <= n+1.
    J = [mp.zero]*(n+1)
    for j in range(n+2):
        y = (j+mp.mpf(".5"))*mp.pi/(n+2)
        z = (mp.cos(y)+1-L)/L
        t,u = mp.one,z
        for k in range(n+1):
            J[k]+=t*(1+mp.cos(y))/(n+2)
            t,u = u,2*z*u-t
    return L,h,q,c,J


def node_poly(z,r,q):
    a,b = mp.one, 1+2*z
    for j in range(1,r):
        a,b=b,2*z*b-a
    return (z-1)*(b-q*a)


def nodes(L,q,r):
    out=[]
    for j in range(r+1):
        theta = j*mp.pi/(r+mp.mpf(".5"))
        for _ in range(20):
            z=mp.exp(mp.j*theta)
            arg=mp.arg(1-q*z)
            derivative=r+mp.mpf(".5")+mp.re(q*z/(1-q*z))
            delta=((r+mp.mpf(".5"))*theta-arg-j*mp.pi)/derivative
            theta-=delta
            if abs(delta)<mp.mpf("1e-106"):
                break
        check(0 <= theta < mp.pi)
        x=2*mp.asin(mp.sqrt(L)*mp.cos(theta/2))
        g=1+q*q-2*q*mp.cos(theta)
        a=(-1)**j*mp.sqrt(q)/(L*g*derivative*(2 if j==0 else 1))
        out.append((mp.cos(theta),x,a))
    ratios=[]
    moments=[]
    for i in range(r+1):
        y = (i+mp.mpf(".5"))*mp.pi/(r+1)
        z=(mp.cos(y)+1-L)/L
        moments.append((z,(1+mp.cos(y))/(r+1),node_poly(z,r,q)))
    for alpha,x,nu in out:
        der=1/(nu*mp.sin(x))
        ratios.append(mp.fsum(g*(v/(z-alpha) if abs(z-alpha)>mp.mpf("1e-65") else der)
                              for z,g,v in moments))
    # Small enough normalized epsilon for the explicit finite tests. TV normalized to one.
    H = mp.fsum(abs(a) for _,_,a in out)
    avg = mp.fsum(abs(a)*v for (_,_,a),v in zip(out,ratios))/H
    K = max(abs((v-avg)*H) for v in ratios)
    e = min(q**r, 1/(2*K))
    mass = [a*(1/H+e*(v-avg)) for (_,_,a),v in zip(out,ratios)]
    check(all((-1)**i*v>0 for i,v in enumerate(mass)))
    err = abs(mp.fsum(map(abs,mass))-1)
    for k in range(1,r+1):
        val = mp.fsum(m*mp.sin(k*x) for m,(_,x,_) in zip(mass,out))
        err = max(err,abs(val/e-(-1)**(k-1)))
    outval = mp.fsum(m*x for m,(_,x,_) in zip(mass,out))
    return err, e, outval, K*q**r


def audit(b,r,stuff):
    L,h,q,c,J = stuff
    kappa=mp.euler-mp.log(h)
    a0=(1-2*h+3*h*h)/(4*h)
    a1=(1+h*h)/(4*h)
    A = mp.fdot(c[:r],J[:r])
    ell = [mp.one]
    for j in range(1,r):
        ell.append(ell[-1]+2*(-1)**j*J[j])
    witness = A+(-1)**(r-1)*c[r]*ell[-1]/2
    # Recover sine coefficient absolute sums without assuming their signs.
    grid = [j*mp.pi/(r+1) for j in range(1,r+1)]
    p,pstar=[],[]
    for x in grid:
        z=(1-L-mp.cos(x))/L
        u,v = mp.one,z
        acc,delta = mp.zero,mp.zero
        for k in range(r):
            acc+=c[k]*u
            delta+=(-1)**(r-1-k)*u/(1 if k else 2)
            u,v = v,2*z*v-u
        p.append(acc*mp.sin(x))
        pstar.append((acc+c[r]*delta)*mp.sin(x))
    err=mp.zero
    for poly,expected in ((p,A),(pstar,witness)):
        coef=[2*mp.fsum(val*mp.sin(j*x) for x,val in zip(grid,poly))/(r+1)
              for j in range(1,r+1)]
        err=max(err,abs(mp.fsum(map(abs,coef))-expected))
        check(all((-1)**i*a>0 for i,a in enumerate(coef)))
    # The pushed density times sin(n*x(phi)) is polynomial in cos(phi) for n<=r.
    moments=[mp.zero]*r
    for k in range(r+1):
        phi=(k+mp.mpf(".5"))*mp.pi/(r+1)
        z=mp.sin(phi/2)
        x=2*mp.asin(mp.sqrt(L)*z)
        m=mp.fsum(w*mp.sin((j+mp.mpf(".5"))*phi) for j,w in enumerate(ell))
        m/=mp.sqrt(L*(1-L*z*z))*(r+1)
        for n in range(1,r+1):
            moments[n-1]+=m*mp.sin(n*x)
    err=max(err,max(abs(v-(-1)**i) for i,v in enumerate(moments)))
    nerr,e,obs,ratio=nodes(L,q,r)
    err=max(err,nerr)
    check(err<mp.mpf("1e-15"))
    return {"B/pi":fmt(b/mp.pi),"R":r,"finite_check_error":fmt(err),
            "kappa_exact":fmt(kappa),"kappa_raw":fmt(A-mp.log(r)),
            "A_corrected_residue_x_R2":fmt(r*r*(A-mp.log(r)-kappa-a0/r)),
            "measure_corrected_residue_x_R2":fmt(r*r*(witness-mp.log(r)-kappa-a1/r)),
            "scaled_c":fmt(c[r]*q**(-r)*mp.sqrt(h*r/mp.pi)),
            "scaled_J":fmt(J[r]*q**r*mp.sqrt(mp.pi*r/h)),
            "node_epsilon_over_budget_qR":fmt(e/q**r),
            "critical_budget_sufficient":fmt(ratio),
            "node_excess_scaled":fmt((obs-e*witness)/(c[r]*mp.sqrt(L)))}


if __name__=="__main__":
    output=[]
    for f in [mp.mpf(".5"),mp.mpf(".75"),mp.mpf(".875")]:
        b=mp.pi*f
        stuff=series(b)
        output.extend(audit(b,r,stuff) for r in (4,8,16,32,64))
    print(json.dumps(output,indent=2))
