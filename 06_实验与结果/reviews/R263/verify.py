"""R263: rational witness, physical address and directed box checks."""
from fractions import Fraction as Q
import json
from pathlib import Path
import random
from itertools import product

def need(test,msg):
    if not test:
        raise ArithmeticError(msg)

def rec(v):
    return tuple(1/Q(q) for q in v)

def dot(a,b):
    return sum(u*v for u,v in zip(a,b,strict=True))

def ranges(vals):
    return [(min(seq),max(seq)) for seq in zip(*vals,strict=True)]

def rational(q):
    return float(q)

def relation(k,b,c):
    return (k,-b,-c,-k+b+c)

def generate(k,b,c,x,y,t,theta,wide):
    d=1+min(Q(1),theta)
    e=k-b-c
    def world(db,dc,w):
        u,v=1/(x+db),1/(y+dc)
        return ((b*u+c*v+e*w)/k,u,v,w)
    points=[world(a,j,f) for f in ([t,t+t**4] if wide else [t])
            for (a,j) in ((0,0),(d,0),(0,d))]
    qb,qc=1/(x+d),1/(y+d)
    qa=max(p[0] for p in points)
    init=(qa,qb,qc,(k*qa-b*qb-c*qc)/e)
    return init,points

def certify_camera(k,b,c,points,wide):
    # Construct a known right-eye ramp. Only the four sparse sites emit measurements.
    scale=Q(1,32*k*k)
    slope=Q(1,4*(k+2))
    sigma=slope/2
    sites=[(b,c),(k,0),(0,k),(0,0)]
    def image(u):
        return Q(1,4)+slope*u
    for p in points:
        for (u,v),qi in zip(sites,p,strict=True):
            need(qi==p[3]+(p[1]-p[3])*u/k+(p[2]-p[3])*v/k,'projection')
    bands=ranges(points)
    need(bands[1][0]>bands[3][1] and bands[2][0]>bands[3][1] and
         scale*(bands[1][1]+bands[2][1])<1,'field of view')
    widths=[]
    for (u,v),(lo,hi) in zip(sites,bands,strict=True):
        phi=1+u
        left,right=image(phi-scale*hi),image(phi-scale*lo)
        samples=(left+sigma,right-sigma)
        need(0<min(samples)<=max(samples)<1 and 0<scale*lo<=scale*hi<1,'radiance')
        common=(max(samples)-sigma,min(samples)+sigma)
        recovered=tuple((image(phi)-value)/(slope*scale) for value in common[::-1])
        need(recovered==(lo,hi),'two channels')
        widths.append((hi-lo)*scale)
    if wide:
        # Single-channel variant. Give each used interval its own slope.
        mag=min(widths)/Q(8*(k+1))
        slopes={pos:2*mag/w for pos,w in zip(sites,widths,strict=True)}
        increments=Q(1,4*(k+1))
        for (u,v),(low,high) in zip(sites,bands,strict=True):
            a=slopes[u,v]
            need(0<a<=increments,'bounded ramp')
            # Exact intensity at the right endpoint u+1 of the interpolation segment.
            top=Q(1,4)+sum(slopes.get((u0,v),increments) for u0 in range(u+1))
            sample=top-a*scale*(low+high)/2
            lo=(top-sample-mag)/(a*scale)
            hi=(top-sample+mag)/(a*scale)
            need((low,high)==(lo,hi) and 0<sample<top<=Q(1,2),'single-channel interval')
    return len(points)*4

def within(answers,init,depths,theta):
    return all((a-z)**2<=(q-z)**2+theta**2 for row in depths
               for a,z,q in zip(answers,row,init,strict=True))

def risk(answers,truths):
    return max(abs(a-z) for row in truths for a,z in zip(answers,row,strict=True))

def disprove(smaller,b0,truths,coeffs,theta):
    # Necessary action boxes only. On each of A, B, C an endpoint equals
    # the initial depth. On Y keep only the desired radius, drop protection.
    limits=[]
    for j,((low,high),q) in enumerate(zip(ranges(truths),b0,strict=True)):
        l,h=high-smaller,low+smaller
        if j!=3:
            need(q in (low,high),'witness')
            l,h=max(l,q-theta),min(h,q+theta)
        if h<l or h<=0:
            return True
        if coeffs[j]<0 and l<=0:
            return False
        limits.append(h if coeffs[j]>0 else l)
    return dot(coeffs,rec(limits))>0

def record(group,k,b,c,x,y,t,theta,wide):
    init,worlds=generate(k,b,c,Q(x),Q(y),Q(t),theta,wide)
    coeff=relation(k,b,c)
    need(all(min(v)>0 and dot(coeff,v)==0 for v in [*worlds,init]),'positive plane')
    per_camera=certify_camera(k,b,c,worlds,wide)
    b0=rec(init)
    depths=[rec(p) for p in worlds]
    span=[u-l for l,u in ranges(depths)]
    d=1+min(Q(1),theta)
    need(span[1]==span[2]==d and max(span)<=d and (min(span)>0)==wide,'span')
    need(max(d/2,d-theta)==1,'independent lower')
    s=min(theta,Q(1))
    independent=(b0[0]+s,b0[1]-s,b0[2]-s,min(p[3] for p in depths))
    need(within(independent,b0,depths,theta) and risk(independent,depths)==1,'independent')
    near=(b0[0]+theta,b0[1]-theta,b0[2]-theta)
    proj=-dot(coeff[:3],rec(near))/coeff[3]
    reached=proj>max(v[3] for v in worlds)
    mx,mi=max(max(b0),*(max(z) for z in depths)),min(min(b0),*(min(z) for z in depths))
    kappa=mx/mi
    ans=dict(case=group,k=k,x=str(x),theta=str(theta),t=str(t),wide=wide,
             kappa=rational(kappa),corners=per_camera)
    if not reached or 1/t-1/proj<2:
        return dict(**ans,finite_stage='not yet in the separated regime')
    common=(*near,1/proj)
    err=risk(common,depths)
    need(err==1/t-1/proj and dot(coeff,rec(common))==0 and
         within(common,b0,depths,theta),'joint')
    need(disprove(err-Q(1,10**14),b0,depths,coeff,theta),'lower box')
    need(disprove(max(span),b0,depths,coeff,theta),'reproduction of observed box')
    need(err<=2*sum(abs(v) for v in coeff)*kappa**2/min(abs(v) for v in coeff),'old upper')
    if group=='critical':
        need(max(Q(0),err-2)**2<=8*k*kappa**3,'critical upper')
        limit=float(err)/float(kappa)**1.5
    else:
        limit=float(err/(kappa**(2 if group=='small' else 1)))
    return dict(**ans,R=rational(err),normalized=limit,beats_square=bool(theta>=1 and err>3))

def using_box(coeff,depths,b0,theta):
    # Treat 1 as a feasible uniform bound on the independent radius.
    interval=ranges(depths)
    need(max(h-l for l,h in interval)<=2,'random span')
    m=min(min(b0),*(min(v) for v in depths))
    M=max(max(b0),*(max(v) for v in depths))
    B=Q(max(abs(v) for v in coeff),min(abs(v) for v in coeff))
    if theta==Q(4,3):
        T=2+8*B*M**2/m**3
    else:
        c=(1/(3*(1-theta/2))-1)/2
        T=max(Q(2),M) if 1/m>c else Q(2)
    # Replace each protection root by a smaller *rational* bound >= tau,
    # still long enough to include b when not clipped by T.
    L=[]
    for (l,h),b in zip(interval,b0,strict=True):
        lo=h-min(T,max(theta,abs(h-b)))
        hi=l+min(T,max(theta,abs(l-b)))
        need(hi>=lo and hi>0,'interval')
        L.append((1/hi,1/lo if lo>0 else None))
    for sign in (1,-1):
        terms=[(sign*v,ends) for v,ends in zip(coeff,L,strict=True)]
        if any(c>0 and hi is None for c,(lo,hi) in terms):
            continue
        val=sum(c*(hi if c>0 else lo) for c,(lo,hi) in terms)
        need(val>=0,'oriented deficit')
    return T<M

def random_check():
    rng=random.Random(26309)
    tested=0
    strict=0
    for coeff in [(1,1,-1,-1),(1,3,-2,-2),(3,7,-8,-2),
                  (1,4,-9,4),(4,-1,-1,-2),(21,-1,-1,-19),(4,-3,-1)]:
        def point():
            while True:
                q=[Q(rng.randrange(1,200),53) for _ in coeff[:-1]]
                z=-dot(coeff[:-1],q)/coeff[-1]
                if z>0:
                    return rec([*q,z])
        for _ in range(36):
            p=point()
            # Choose separate worlds close to p by convex combinations in inverse depth.
            latent=[point() for _ in range(3)]
            scale=Q(rng.choice([1,10,100,1000,10000]))
            beta=Q(1)
            while True:
                depths=[tuple(scale*x for x in p)]
                for other in latent:
                    depths.append(tuple(scale/((1-beta)/u+beta/v) for u,v in zip(p,other,strict=True)))
                if max(h-l for l,h in ranges(depths))<=2:
                    break
                beta/=2
            b0=tuple(scale*q for q in point())
            for theta in (Q(4,3),Q(7,5),Q(3,2),Q(15,8),Q(199,100)):
                strict+=using_box(coeff,depths,b0,theta)
                tested+=1
    return dict(cases=tested,tighter_than_range=strict)

def run():
    rows=[]
    scales=[64,128,256,1024,4096]
    for wide in (False,True):
        for L,t in product(scales,[Q(0),Q(1,3),Q(1,2),Q(1),Q(6,5),Q(5,4),Q(4,3)-Q(1,32)]):
            rows.append(record('small',4,1,1,L,L,Q(1,L**2),t,wide))
        for L in [*scales,16384]:
            rows.append(record('critical',9,1,4,L-1,2*L-1,Q(1,L**3),Q(4,3),wide))
        for current in [Q(7,5),Q(3,2),Q(5,3),Q(9,5),Q(19,10),Q(199,100)]:
            k=int(2*current/(2-current))+2
            u=Q(4,k-4)
            for p in (4,6,8):
                rows.append(record('linear',k,1,1,u,u,Q(1,10**p),current,wide))
    need(any(v.get('beats_square') for v in rows),'square misuse')
    # A critical-budget negative control. The symmetric family does not separate.
    for L in scales:
        t=Q(1,L**2)
        q=Q(4,3)
        init,_=generate(4,1,1,Q(L),Q(L),t,q,False)
        near=rec(init)
        gap=2/(near[0]+q)-1/(near[1]-q)
        need(gap<=t,'equal-weight cancellation')
    return dict(grid=rows,total=len(rows),reached=sum('R' in row for row in rows),
                random_boxes=random_check(),symmetric_negative=len(scales))

if __name__=='__main__':
    data=run()
    text=json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n'
    print({k:v for k,v in data.items() if k!='grid'})
    for row in data['grid']:
        if 'R' not in row:
            print('early',row)
    path=Path(__file__).with_name('checks.json')
    if path.exists():
        need(path.read_bytes()==text.encode('ascii'),'replay changed')
    else:
        path.write_bytes(text.encode('ascii'))
