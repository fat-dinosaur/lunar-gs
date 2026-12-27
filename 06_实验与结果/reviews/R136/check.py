"""Small finite identities for the strip argument. No inference from rates."""
from cmath import exp, sin, cos, tanh
from math import atanh, ceil, cosh, fsum, log, pi, sin as rsin, tanh as rtanh
from random import Random

GAMMA=0.5772156649015328606


def need(test):
    if not test:
        raise ValueError("finite identity failed")


def sinc(x):
    return rsin(pi*x)/(pi*x) if x else 1.


def kernel_sum(n,x):
    return rsin(pi*x)*fsum(1/rsin(pi*(x+j)/n) for j in range(n))/n


def cardinal():
    # Direct finite cosine coefficients and the residues of the cardinal kernel.
    err=0.
    for n in (2,3,4,7,16,31,128,256):
        c=kernel_sum(n,.5)
        for x in (.031,.24,.4,.5,.63,.91):
            p=fsum(cos(pi*r*(.5-x)/n).real/(n*cos(pi*r/(2*n)).real)
                   for r in range(1-n,n,2))
            err=max(err,abs(p-kernel_sum(n,x)))
            need(p<=c+1.e-12)
        need(abs(c-2/pi*(log(n)+GAMMA+log(8/pi)))<1/n**2)
    need(err<3.e-12)
    return err


def correction():
    # Check the triangular Fourier density and the sign of the modulation.
    g=Random(136)
    d={k:g.uniform(-1,1) for k in range(-12,13)}
    n=7
    sigma=pi/n
    m=8192
    worst=0.
    for x in (-5.73,-.5,.29,11.7):
        raw=fsum(v*sinc(x-k) for k,v in d.items())
        ref=fsum(v*sinc(x-k)*sinc((x-k)/n) for k,v in d.items())
        integral=fsum((1-(i+.5)/m)*fsum((-1)**k*v*rsin(sigma*(i+.5)/m*(x-k))
                    for k,v in d.items()) for i in range(m))*sigma/(m*pi)
        worst=max(worst,abs(raw-rsin(pi*x)*integral-ref))
    need(worst<1e-8)
    return worst


def zero(t,w,y):
    lo,hi=0.,y/w+1.
    for _ in range(80):
        mid=(lo+hi)/2
        if t*rtanh(mid)+w*mid>y:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def residue(t,w):
    # V(z)=cos(hz), z=A tanh u, t=hA. Use non-asymptotic contours.
    m=4
    U=zero(t,w,(m+.5)*pi)
    v=.44
    beta=.23
    def f(z):
        return exp(-beta*z*z)*cos(t*tanh(z))/sin(t*tanh(z)+w*z)
    corners=[-U-1j*v,U-1j*v,U+1j*v,-U+1j*v]
    value=0j
    for a,b in zip(corners,corners[1:]+corners[:1]):
        steps=2048
        s=(b-a)/steps
        value+=s*sum((1 if j in (0,steps) else 2*(1+j%2))*f(a+s*j)
                     for j in range(steps+1))/3
    total=0j
    for j in range(-m,m+1):
        u=zero(t,w,abs(j)*pi)
        total+=(-1)**j*exp(-beta*u*u)*cos(t*tanh(u))/(w+t/cosh(u)**2)
    err=abs(value/(2j*pi)-total)
    need(err<5e-12)
    return err


def blocks():
    # Direct vs grouped odd cardinal sums, including the missing origin.
    r=8192
    t,w=4.,10.
    a=r+.5
    data=[0]+[(-1)**int((t*n/a+w*atanh(n/a))/pi) for n in range(1,r+1)]
    arr=[-v for v in data[:0:-1]]+data
    changes=[j-r-.5 for j in range(1,len(arr))
             if arr[j]!=arr[j-1] and j!=r]
    med=changes.index(.5)
    worst=0.
    for j in range(-4,5):
        b=changes[med+j]
        expect=ceil(a*rtanh(zero(t,w,abs(j)*pi)))-.5
        if j:
            need(abs(b)==expect)
        raw=fsum((-1)**(i-r)*v*sinc(b-i+r) for i,v in enumerate(arr))
        paired=fsum((2*n*data[n])/(b*b-n*n) for n in range(1,r+1))*rsin(pi*b)/pi
        need((-1)**(j+1)*raw*rsin(pi*b)>0)
        worst=max(worst,abs(raw-paired))
    need(worst<1.e-11)
    return worst


if __name__=="__main__":
    print("absolute finite errors",dict(cardinal=cardinal(),density=correction(),odd=blocks(),
          residues=max(residue(t,6.) for t in (0.,.7,4.,7.5))))
