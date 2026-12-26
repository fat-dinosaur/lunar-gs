"""Run all certificates and an independent floating-point rendering sanity check."""
from math import pi,sin,exp,cos
from cmath import exp as phase
from center import Q, certify, cdf, HALF, ERROR, bracket
from periodic import lower
from waves import I,PI,trig,transfer,test
from ranges import sweep,fixed
from filters import TABLE,VERTICAL,violations


def render(n,d):
    if n==7:
        q,r=6*pi/7,pi/28
        waves=[(.00745,r)]
    else:
        q,r=4*pi/5,2*pi/5
        waves=[(.0018,r),(.00175,-r)]
    def H(t):
        return exp(-9*t*t/32)*sin(t/2)/(t/2) if t else 1.
    e=1+.5j*sin(q)
    b=(e*phase(-1j*q*d)-1)/(phase(-2j*pi*d)-1)
    src=[(a*u/(H(w)*H(v)),w,v) for a,v in waves for u,w in ((1-b,q),(b,q-2*pi))]
    if n==7:
        a=.0077/H(q)
        src.extend([(a,0.,q),(-a/6,0.,3*q),(a*H(3*q)/H(3*q-2*pi)/6,0.,3*q-2*pi)])
    def image(x,y):
        return .5+sum((u*H(w)*H(v)*phase(1j*(x*w+y*v))).real for u,w,v in src)
    def obs(i,j):
        return .5+sum(a*cos(q*i+v*j) for a,v in waves)+(.0077*cos(q*j) if n==7 else 0)
    for i in range(-8,9):
        for j in range(-8,9):
            assert abs(image(i,j)-obs(i,j)) < 2e-14
            assert abs(image(i+d,j)-obs(i,j)-(obs(i+1,j)-obs(i-1,j))/4)<2e-14
    # Check a translated crop from the simulated field, without relying on
    # cancellation of the mixed frequencies in the certificate.
    if abs(d)==.5:
        for origin in (0,d):
            for kind in ("center","forward","true"):
                xx=xy=yy=0.
                for i in range(-2,n-2):
                    for j in range(1,n+1):
                        x=i+origin
                        if kind=="center":
                            gx=(image(x+1,j)-image(x-1,j))/2
                            gy=(image(x,j+1)-image(x,j-1))/2
                        elif kind=="forward":
                            gx=image(x+1,j)-image(x,j)
                            gy=image(x,j+1)-image(x,j)
                        else:
                            def grad(h,k):
                                return sum((1j*(h*w+k*v)*u*H(w)*H(v)*phase(1j*(x*w+j*v))).real
                                           for u,w,v in src)
                            gx,gy=grad(1,0),grad(0,1)
                        xx+=gx*gx
                        xy+=gx*gy
                        yy+=gy*gy
                gap=((xx-yy)**2+4*xy**2)**.5
                minimum=((xx+yy-gap)/(2*n*n))**.5
                ratio=(xx+yy+gap)/(xx+yy-gap)
                floor,cap={
                    (7,"center"):(.002045,1.67), (7,"forward"):(.01025,1.08),
                    (7,"true"):(.01466,1.355), (5,"center"):(.00104,2.63),
                    (5,"forward"):(.00159,5.17), (5,"true"):(.00223,6.97)
                }[n,kind]
                assert minimum>floor and ratio<cap
    return image


def row_separator():
    q=I("2.29")
    a=I(".00445")
    c,s=trig(q/4)
    row=a*(c/transfer(q)+s/transfer(2*PI-q))
    # Direct period-2 square wave response, integrating inside [-12.5,12.5].
    val=sum((-1 if j%2 else 1)*(cdf(j+HALF)-cdf(j-HALF)) for j in range(-12,13))
    radius=50*ERROR+2*(1-cdf(Q("12.5"))+ERROR)
    square=I(val-radius,val+radius)
    plane=a/(square*transfer(q))
    assert max(plane.u,row.u)<Q(".49")
    print("separator field cost <",bracket(plane.u,True,9),
          "independent rows <",bracket(row.u,True,9))
    mixed=2*a*trig(q)[1]
    for m,delta in ((4,Q(".00001")),(8,Q(".00004"))):
        u,c=map(Q,TABLE[m][1])
        cutoff=u*Q(VERTICAL[1][2])
        assert mixed.l>cutoff+2*(1+c)*delta
        print("separator m",m,"measured >",bracket(mixed.l,False,10),
              "cutoff <",bracket(cutoff,True,10),"stable at",delta)
        grid=[[.5+(-1)**j*.00445*sin(2.29*i) for i in range(-m,m+1)] for j in range(2)]
        assert not list(violations(grid[:1],grid[:1],m))
        failure=list(violations(grid,grid,m,delta))
        assert len(failure)==1 and failure[0][:4]==("forward",1,0,m)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for n in (7,5):
        for d in (-1,1):
            test(n,d)
            sweep(n,d)
            for shift in (.2,.4,.5):
                image=render(n,d*shift)
                grid=[[image(i,j) for i in range(17)] for j in range(9)]
                other=[[image(i+d*shift,j) for i in range(17)] for j in range(9)]
                assert not list(violations(grid,other,4))
    print("synthetic render and finite-filter checks passed")
    fixed()
    vf=4*cdf(HALF)-2
    vc=2*cdf(1)-1
    assert vf+4*ERROR<Q(VERTICAL[1][2]) and vc+2*ERROR<Q(VERTICAL[2][2])
    print("vertical L1",bracket(vf+4*ERROR,True),bracket(vc+2*ERROR,True))
    for m,row in TABLE.items():
        up=[]
        for s,(u,c) in zip((-1,1),row):
            lo,hi,cost=certify(m,s)
            assert hi<Q(u) and cost<Q(c)
            up.append(hi)
            if m==16:
                attainable=lower(m,s)
                assert lo>attainable
        rss=I(up[0]**2+up[1]**2).sqrt()
        print("tensor root-min bound",m,bracket(rss.u,True,10))
    row_separator()
    print("psf_plane certificates verified")


if __name__=="__main__":
    main()
