"""Directed rational intervals for optical-transfer budgets and structure tensors."""
from math import factorial, isqrt
from center import Q, bracket
from rational import PI_LO, PI_HI

S=10**36


class I:
    def __init__(self,lo,hi=None):
        if isinstance(lo,I):
            assert hi is None
            self.l,self.u=lo.l,lo.u
            return
        if hi is None:
            hi=lo
        assert not isinstance(lo,float) and not isinstance(hi,float)
        assert Q(lo)<=Q(hi)
        self.l=Q((S*Q(lo))//1,S)
        self.u=Q(-((-S*Q(hi))//1),S)

    def __neg__(self):
        return I(-self.u,-self.l)

    def __add__(self,b):
        b=I(b)
        return I(self.l+b.l,self.u+b.u)

    __radd__=__add__

    def __sub__(self,b):
        return self+(-I(b))

    def __rsub__(self,b):
        return I(b)+(-self)

    def __mul__(self,b):
        b=I(b)
        z=[x*y for x in (self.l,self.u) for y in (b.l,b.u)]
        return I(min(z),max(z))

    __rmul__=__mul__

    def __truediv__(self,b):
        b=I(b)
        assert b.l>0
        return self*I(1/b.u,1/b.l)

    def sqrt(self):
        assert self.l>=0
        return I(Q(isqrt((self.l*S*S)//1),S),Q(1+isqrt((self.u*S*S)//1),S))

    def square(self):
        return self*self


PI=I(PI_LO,PI_HI)


def trig(x):
    assert max(abs(x.l),abs(x.u))<9
    v=I(1)
    a=I(0)
    b=I(0)
    for j in range(128):
        s=(-1)**(j//2)
        if j%2:
            b+=s*v
        else:
            a+=s*v
        v=v*x/(j+1)
    tail=Q(9**128,factorial(128))
    return a+I(-tail,tail),b+I(-tail,tail)


def transfer(x):
    z=x*x*9/32
    assert 0<=z.l<=z.u<20 and x.l>0
    v=e=I(1)
    for j in range(1,161):
        v=v*z/j
        e+=v
    e+=I(0,Q(2*20**161,factorial(161)))
    return trig(x/2)[1]/(x/2)/e


def length(z):
    return (z[0]*z[0]+z[1]*z[1]).sqrt()


def linear(a,x,b,y):
    return tuple(a*u+b*v for u,v in zip(x,y,strict=True))


def covariance(amplitude,x,y):
    def dot(a,b):
        return sum(u*v for u,v in zip(a,b,strict=True))
    return [amplitude**2*dot(a,b)/2 for a,b in [(x,x),(x,y),(y,y)]]


def tensor(rows):
    xx,xy,yy=map(sum,zip(*rows,strict=True))
    gap=((xx-yy).square()+4*xy*xy).sqrt()
    lo=(xx+yy-gap)/2
    hi=(xx+yy+gap)/2
    return lo.sqrt(),hi/lo


def test(mode,d):
    if mode==7:
        q,r=6*PI/7,PI/28
        waves=[(Q(".00745"),r)]
        vertical=Q(".0077")
    else:
        assert mode==5
        q,r=4*PI/5,2*PI/5
        waves=[(Q(".0018"),r),(Q(".00175"),-r)]
        vertical=0
    u,w=trig(q/2)
    v=trig(q)[1]/2
    t=(u+d*v*w,v*u-d*w)
    alpha=linear(Q(1,2),(I(1),I(0)),Q(1,2),t)
    beta=linear(Q(1,2),(I(1),I(0)),Q(-1,2),t)
    budget=(length(alpha)/transfer(q)+length(beta)/transfer(2*PI-q))/transfer(r)
    budget*=sum(a for a,_ in waves)
    if vertical:
        correction=transfer(3*q)*(-1)/transfer(3*q-2*PI)
        assert 0<correction.l and correction.u<Q(".000001")
        budget+=vertical*(I(3).sqrt()/2+correction/6)/transfer(q)
    assert budget.u<Q(".496")
    print("size",mode,"sign",d,"radiance cost <",bracket(budget.u,True,10))
    for frame in (0,1):
        e=I(1) if not frame else length((I(1),v))
        def discrete(a,b,kind):
            ca,sa=trig(a)
            cb,sb=trig(b)
            if kind=="center":
                return (I(0),sa),(I(0),sb)
            return (ca-1,sa),(cb-1,sb)
        for kind in ("center","forward","true"):
            rows=[]
            for a,b in waves:
                if kind=="true":
                    x=linear(q,alpha,(-1)**frame*(q-2*PI),beta)
                    y=linear(b,alpha,(-1)**frame*b,beta)
                else:
                    x,y=discrete(q,b,kind)
                    x=tuple(e*z for z in x)
                    y=tuple(e*z for z in y)
                rows.append(covariance(a,x,y))
            if vertical:
                if kind=="true":
                    rows.append([I(0),I(0),vertical**2*q*q/2])
                    extra=vertical*2*PI*transfer(3*q)/(6*transfer(q))
                    rows.append([I(0),I(0),extra*extra/2])
                else:
                    rows.append(covariance(vertical,*discrete(I(0),q,kind)))
            root,cond=tensor(rows)
            print(" frame",frame,kind,"root min >",bracket(root.l,False,9),
                  "condition <",bracket(cond.u,True,8))
            if kind=="center" and mode==7:
                assert root.l>Q(".002") and cond.u<2
            if kind=="forward" and mode==7:
                assert root.l>Q(".01") and cond.u<2
        rms=(I(sum(a*a for a,_ in waves))/2).sqrt()*4*w*trig(r/2)[1]*e
        print(" frame",frame,"mixed forward RMS >",bracket(rms.l,False,9))


if __name__=="__main__":
    for n in (7,5):
        for d in (-1,1):
            test(n,d)
