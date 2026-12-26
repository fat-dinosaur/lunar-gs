"""Deterministic R082 filter checks in 145 digits. No imports from earlier work."""
from mpmath import mp
import json

mp.dps = 145


def require(condition, why):
    if not condition:
        raise ArithmeticError(why)


def fmt(x):
    return mp.nstr(x, 12)


def polys(B, R):
    """F'(z) by convolution of two inverse-square-root series, then exp(n F)."""
    c = mp.cos(B)
    q = mp.tan(B/4)**2
    m = R//4
    b = [mp.binomial(2*j,j)/4**j for j in range(m+1)]
    df = [mp.fsum(b[i]*b[j-i]/((1+c)**i*2**(j-i))
                  for i in range(j+1))/mp.sqrt(2*(1+c)) for j in range(m)]
    out = []
    for k in range(m+1):
        n = R-k
        p = [mp.one]
        for j in range(1,k+1):
            p.append(n*mp.fdot(df[:j],p[::-1])/j)
        require(min(p)>0,"Taylor positivity")
        log_cost = -k*mp.log(q)+mp.log(mp.polyval(p[::-1],2))
        out.append((k,n,p[::-1],log_cost))
    return out


def cosine_table(R):
    # R+1 cosine midpoints integrate degree 2R+1; the extra test points are off-grid.
    grid = [mp.pi*(i+mp.mpf(".5"))/(R+1) for i in range(R+1)]
    table = [[mp.cos(k*x) for x in grid] for k in range(R+1)]
    return grid,table


def run(B,R,table):
    grid,dct = table
    c = mp.cos(B)
    q = mp.tan(B/4)**2
    gamma = -mp.log(q)
    candidates = polys(B,R)
    profiles=[("0",mp.zero),("logR",mp.log(R)),("sqrtR",mp.sqrt(R)),
              ("R/logR",R/mp.log(R)),("R",mp.mpf(R))]
    output=[]
    for label,a in profiles:
        d = 1+max(mp.zero,mp.log(R/(1+a)))
        V = mp.log1p(R/(1+a/d))
        ceiling=a*min(mp.mpf(".5"),gamma/2)
        k,n,p,log_cost = max((item for item in candidates if item[3]<=ceiling),
                             key=lambda t:t[0])
        U = q**n*mp.polyval(p,2)
        sigma = mp.sqrt(mp.mpf(k+1)/n)

        def h(x):
            z = 1+mp.cos(x)
            y = (3+c-2*z)/(1-c)
            cheb = (mp.cosh(n*mp.acosh(y)) if y>1 else
                    mp.cos(n*mp.acos(max(-mp.one,y))))
            return q**n*cheb*mp.polyval(p,z)

        values = [h(x) for x in grid]
        mu = mp.fsum(values)/(R+1)
        require(mu>0,"mean")
        coefs = [mp.fdot(row,values)/((R+1)*mu) for row in dct]
        require(max(map(abs,coefs))<=1+2*U/mu+mp.mpf("1e-80"),"mass ratio")
        weights = [-2*coefs[j]/j for j in range(1,R+1)]

        # Polynomial derivative identity, including both passband endpoints.
        error=abs(coefs[0]-1)
        probe=mp.zero
        for x in (mp.zero,B/3,B*mp.mpf(".823"),B,mp.pi-mp.mpf(".01"),mp.pi):
            deriv=mp.fsum(j*b*mp.cos(j*x) for j,b in enumerate(weights,1))
            error=max(error,abs(deriv-1+h(x)/mu))
            if x<=B:
                require(abs(h(x))<=U*(1+mp.mpf("1e-60")),"passband")
                val=mp.fsum(b*mp.sin(j*x) for j,b in enumerate(weights,1))
                probe=max(probe,abs(x-val)*n*sigma/U)
        require(error<mp.mpf("1e-15"),"derivative identity")
        output.append({"B_pi":fmt(B/mp.pi),"R":R,"ell":label,"K":k,
                       "mean_over_sigma":fmt(mu/sigma),"log_U_over_qR":fmt(log_cost),
                       "abs_cost_minus_V":fmt(mp.fsum(map(abs,weights))-V),
                       "scaled_residual_on_probes":fmt(probe),"identity_error":fmt(error)})
    return output


if __name__=="__main__":
    records=[]
    for radius in (16,32,64):
        table=cosine_table(radius)
        for j in (2,4,7):
            records.extend(run(j*mp.pi/8,radius,table))
    print(json.dumps(records,indent=2))
