"""Certified periodic feasible fields for the all-integer centered objective."""
from center import Q, HALF, T, kernel, cdf, inverse, norm, product, bracket

R=Q(1,10**21)
ERROR=Q(1,10**34)


def field(r,s):
    k=len(r)
    period=2*k-(s<0)
    h=Q(period,2)
    jumps=[]
    tail=(-1)**k*(-1 if s>0 else 1)
    for offset in (-period,0,period):
        if s>0:
            jumps.extend([(offset,2),(offset+h,-2*(-1)**k)])
        for i,a in enumerate(r):
            w=-2*(-1)**i
            jumps.extend([(offset-a,s*w),(offset+a,w)])
    def b(x):
        return tail+sum(w*cdf(x-T-u) for u,w in jumps)
    jac=[]
    err=[]
    for i in range(k):
        err.append(b(i)-s*b(i+HALF))
        row=[]
        for j,a in enumerate(r):
            def derivative(x):
                return -2*(-1)**j*sum(s*kernel(x-T-u+a)-kernel(x-T-u-a)
                                         for u in (-period,0,period))
            row.append(derivative(i)-s*derivative(i+HALF))
        jac.append(row)
    return b,err,inverse(jac)


def lower(m,s):
    k=m+1
    assert 8<=m<=16
    period=2*k-(s<0)
    r=[j+HALF*(s>0)+(Q(".3") if s>0 else Q(".41"))*Q(".6")**j for j in range(k)]
    scale=10**28
    for iteration in range(10):
        b,err,d=field(r,s)
        step=product(d,err)
        if max(map(abs,step))<R/4:
            break
        r=[Q(round((t-u)*scale),scale) for t,u in zip(r,step,strict=True)]
    else:
        raise ValueError("No certificate candidate")
    assert r[0]>R and r[-1]+R<period*HALF and all(v-u>2*R for u,v in zip(r,r[1:]))
    delta=max(map(abs,step))+norm(d)*ERROR
    slope=norm(d)*(24*k*R+ERROR)
    assert slope<1 and delta+slope*R<R
    obj=abs(b(1)-b(-1))/4
    radius=6*k*R+ERROR
    print("period",period,s,"feasible >",bracket(obj-radius,False,16))
    return obj-radius


if __name__=="__main__":
    for s in (-1,1):
        lower(16,s)
