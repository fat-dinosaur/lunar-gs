"""E015: sharpness, cusp, non-identifiability and support counterexamples."""
from math import erfc, exp, fsum, pi, sqrt
from fractions import Fraction as F
import numpy as np
from camera import lattice
from moment import Stencil, VAR
from pressure_grid import H


def kink(x,s):
    """Gaussian convolution of the distance to the closest even integer."""
    # Slopes alternate; disjoint intervals cover [-40,41] (s<=.375).
    terms=[]
    slopes=[]
    for j in range(-40,41):
        a,b=(j-x)/s,(j+1-x)/s
        prob=.5*(erfc(a/sqrt(2))-erfc(b/sqrt(2))) if j>=x else (
              .5*(erfc(-b/sqrt(2))-erfc(-a/sqrt(2))))
        first=x*prob+s*(exp(-.5*a*a)-exp(-.5*b*b))/sqrt(2*pi)
        g=(-1)**j
        terms.append(g*(first-j*prob)+(j%2)*prob)
        slopes.append(g*prob)
    return fsum(terms),fsum(slopes)


def sweep():
    records=[]
    for h in H:
        grid=lattice(h)
        velocity=np.zeros_like(grid)
        velocity[...,0]=1.
        for phase in (.27,-.27):
            x=phase*h
            q=np.array([x,.19*h])
            f=Stencil(grid,velocity,q,h).fit()
            q4=grid[...,0]**4
            y,d=f.apply(q4)
            y0=x**4+6*x*x*VAR*h*h+3*VAR**2*h**4
            d0=-4*x**3-12*x*VAR*h*h
            wave=abs(grid[...,0]-2*np.rint(grid[...,0]/2))
            r,u=f.apply(wave)
            z,grad=kink(x,sqrt(VAR)*h)
            records.append(dict(h=h,phase=phase,value_err=y-y0,derivative_err=d-d0,
                normalized_value=(y-y0)/h**4,normalized_response=(d-d0)/h**3,
                corner_value_error=r-z,corner_derivative_error=u+grad,
                true_aliased_derivative_gap=2*pi/h*exp(-2*pi*pi*VAR)))
    return records


def obstructions():
    a=F(9,16)
    # Difference j^3-j isolates |j|=2, on whichever side entered the circle.
    cusp=[]
    for n in (2,4,8,16,32,64):
        p=F(1,2**n)
        outer=(p**3+(3*a-1)*p)/6
        # For j in {-2,-1,0,1,2}, j^4-j^2 equals 12 on the outer nodes.
        difference=p*p+12*outer
        cusp.append(dict(n=n,mass=float(outer),left=float(-difference/p),
                         right=float(difference/p),symmetric=0.,
                         smooth_target=float(p**3+6*a*p)))
    return dict(half_shift_minimum=.25,requested_variance=.49**2,
                positive_half_plane_mean_min=1.,required_mean=0.,
                column_variance_max=0.,required_variance=VAR,
                left=float(-2*(3*a-1)),right=float(2*(3*a-1)),cusp=cusp)


if __name__=="__main__":
    import json
    from study import write_csv,report,RUN
    dest=RUN/"edge_phase"
    dest.mkdir(exist_ok=False,parents=True)
    r=sweep()
    assert all(abs(x["normalized_value"]-r[0]["normalized_value"])<1e-14
               and abs(abs(x["normalized_response"])-abs(r[0]["normalized_response"]))<1e-14
               for x in r)
    write_csv(dest/"phase.csv",r)
    report(dest/"limits.json",obstructions())
    print(r[0],r[-1])
