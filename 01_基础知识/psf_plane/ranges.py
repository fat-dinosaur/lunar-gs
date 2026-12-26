"""Check entire phase intervals and the fixed-surface pair."""
from waves import I,Q,PI,trig,transfer,length,tensor,covariance,bracket


def sweep(mode,sign):
    if mode==7:
        q,r=6*PI/7,PI/28
        a=Q(".00745")
        vertical=Q(".0077")*I(".867")/transfer(q)
        start=Q(".1") if sign<0 else Q(".05")
    else:
        q,r=4*PI/5,2*PI/5
        a=Q(".00355")
        vertical=I(0)
        start=Q(".15") if sign<0 else Q(".05")
    b=trig(q)[1]/2
    e=length((I(1),b))
    ca=a*I(1)/(transfer(q)*transfer(r))
    cb=a*I(1)/(transfer(2*PI-q)*transfer(r))
    def top(u,l,h):
        t=u*sign*((l+h)/2)
        c,s=trig(t)
        base=length((c-b*s-1,s+b*c))
        return base+e*I(max(abs(u.l),abs(u.u)))*((h-l)/2)
    def bound(l,h):
        den=2*trig(PI*l)[1]
        return vertical+(ca*top(2*PI-q,l,h)+cb*top(-q,l,h))/den
    leaves=[]
    def visit(l,h,depth):
        assert depth<18
        value=bound(l,h)
        if value.u<Q(".497"):
            leaves.append(value.u)
        else:
            m=(l+h)/2
            visit(l,m,depth+1)
            visit(m,h,depth+1)
    visit(start,Q(1,2),0)
    print("interval",mode,sign,start,"to 1/2",len(leaves),"parts, cost <",bracket(max(leaves),True,10))


def fixed():
    q,r=6*PI/7,PI/28
    a,v=Q(".0108"),Q(".0077")
    k=2*PI-q
    cq,sq=trig(q/4)
    ck,sk=trig(k/4)
    alpha=sk/(sq+sk)
    beta=1-alpha
    e=alpha*cq+beta*ck
    cost=a*(alpha/transfer(q)+beta/transfer(k))/transfer(r)+I(v)/transfer(q)
    assert cost.u<Q(".479") and e.l>Q(".711") and e.u<Q(".712")
    print("fixed field cost <",bracket(cost.u,True,10))
    c,s=trig(q)
    d,t=trig(r)
    for frame in (0,1):
        scale=e if frame else I(1)
        for kind in ("center","forward","true"):
            if kind=="true":
                gx=(alpha*q*cq-beta*k*ck,alpha*q*sq+beta*k*sk) if frame else (alpha*q-beta*k,I(0))
                gy=(scale*r,I(0))
                gv=(q,I(0))
            elif kind=="center":
                gx=(scale*s,I(0))
                gy=(scale*t,I(0))
                gv=(s,I(0))
            else:
                gx=(scale*(c-1),scale*s)
                gy=(scale*(d-1),scale*t)
                gv=(c-1,s)
            root,cond=tensor([covariance(a,gx,gy),covariance(v,(I(0),I(0)),gv)])
            if kind=="center":
                assert root.l>Q(".002") and cond.u<3
            if kind=="forward":
                assert root.l>Q(".01") and cond.u<4
            print("fixed",frame,kind,"root min >",bracket(root.l,False,9),
                  "condition <",bracket(cond.u,True,7))


if __name__=="__main__":
    fixed()
    for n in (7,5):
        for d in (-1,1):
            sweep(n,d)
