"""Exact, self-contained checks of the two image constructions and metric bounds."""
from fractions import Fraction as Q
from itertools import permutations,product
from math import isqrt
from pathlib import Path
import argparse,json

def check(b):
    if not b:
        raise AssertionError('failed exact comparison')

def affine(field,n,m):
    base=field[0,0]
    gx=field[1,0]-base
    gy=field[0,1]-base
    check(all(v==base+gx*x+gy*y for (x,y),v in field.items()))

def photo(n,m,worlds):
    """Synthesize integer-sampled right and left images. Reconstruct all bands."""
    out={}
    for w in worlds:
        affine(w,n,m)
        for (x,y),d in w.items():
            check(0<d<1)
            if x<n:
                check(x+1-d < x+2-w[x+1,y])
            # Calibrated X,Y,Z in metres. Use f=100 and B=1/400.
            z=Q(1,4)/d
            X=(x+1)*z/100
            Y=y*z/100
            check(100*(X-Q(1,400))/z==x+1-d and 100*Y/z==y)
    for k in worlds[0]:
        s=[w[k] for w in worlds]
        out[k]=min(s),max(s)
    # One monochrome ramp per row or two identical channels, one global noise.
    width=min(b-a for a,b in out.values())
    check(width>0)
    g=Q(1,4*(n+2))
    for channels,sig in ((1,width/(8*(n+1))),(2,g/2)):
        for y in range(m+1):
            right=[Q(1,4)]
            for x in range(n+1):
                a,b=out[x,y]
                right.append(right[-1]+(g if channels==2 else 2*sig/(b-a)))
            check(right[-1]<1 and min(right)>0)
            for x in range(n+1):
                a,b=out[x,y]
                step=right[x+1]-right[x]
                low=right[x+1]-b*step
                high=right[x+1]-a*step
                ys=[low+sig,high-sig] if channels==2 else [(low+high)/2]
                check(step>0 and 0<=min(ys)<=max(ys)<=1)
                # Recover intersection from the actually stored samples.
                lower=(right[x+1]-(min(ys)+sig))/step
                upper=(right[x+1]-(max(ys)-sig))/step
                check((lower,upper)==(a,b))
                for w in worlds:
                    q=w[x,y]
                    predicted=right[x]*q+right[x+1]*(1-q)
                    check(all(abs(obs-predicted)<=sig for obs in ys))
    return out

def disp_grid(n,m,t):
    """Generate R252 rectangular witnesses; rotate tall and wide grids."""
    g=n*m
    boxes=[{} for _ in range(4)]
    action={}
    rotate=(m==1)
    for x,y in product(range(n+1),range(m+1)):
        a,b,i,j=(m,n,y,x) if rotate else (n,m,x,y)
        u,v=Q(i,a),Q(j,b)
        if t<=1 and g>1:
            z=1+b*i-j
            # Separate coefficients after interpolating each world.
            data=((1+t)*z,
                  (1+t)*z+2*(1-t)*(u-Q(j,g))+2*t*(u-v),
                  (1+t)*z+(1-t)*(Q(z-i,g+1-a)-1)-2*t*v,
                  (1+t)*z+(1+t)*(u-1))
            target=t*(2*z-1)
            ratio=3+g*(1-t)
        else:
            f=min(1+t,Q(2))
            z0=2*u+2*v-1
            data=[f*k for k in (z0,u+v,z0-u,z0-v)]
            target=min(t,Q(3,2))*z0
            ratio=3 if t<1 else max(Q(3,2),6-3*t)
        for w,s in zip(boxes,data,strict=True):
            w[x,y]=s
        action[x,y]=target
    affine(action,n,m)
    scale=Q(1,4)/(1+max(abs(v) for w in boxes for v in w.values()))
    frames=[{k:Q(1,2)+scale*z for k,z in w.items()} for w in boxes]
    bands=photo(n,m,frames)
    worst=Q(0)
    for k in action:
        assert_budget=Q(1,2)+scale*action[k]
        check(0<assert_budget<1)
        for z in bands[k]:
            worst=max(worst,abs(z-assert_budget))
            check((assert_budget-z)**2<=(Q(1,2)-z)**2+(scale*t)**2)
    check(worst==ratio*scale)
    return len(action)

def root_upper(v):
    """Upper bound to sqrt(v) by the next 10^-45 with integer arithmetic."""
    p=10**45
    j=isqrt(v.numerator*p*p//v.denominator)
    return Q(j+(Q(j*j,p*p)<v),p)

def relaxed_possible(b,truth,tau,R,shared):
    # Enlarge the feasible interval on purpose. Failure certifies infeasibility.
    boxes=[]
    for j,base in enumerate(b):
        limits=[(u,min(R,root_upper((u-base)**2+tau**2))) for u in truth[j]]
        low=max(u-v for u,v in limits)
        high=min(u+v for u,v in limits)
        if low>high or high<=0:
            return False
        if shared:
            # Only need the direction qY=qB+qC-qA in the four-corner example.
            boxes.append((1/high,1/low if low>0 else None))
    if not shared:
        return True
    a,c,d,y=boxes
    return (a[1] is None or y[1] is None or y[1]+a[1]>=c[0]+d[0])

def metric(t,theta):
    a=2-2*t
    xy=((0,0),(1,0),(0,1),(1,1))
    planes=[]
    for last in (t,t+t**4):
        part=(2*t-last)/2
        for i,j,k in sorted(set(permutations((Q(0),part,part)))):
            planes.append(dict(zip(xy,(u/4 for u in (a+i,1-j,1-k,last)),strict=True)))
    box=photo(1,1,planes)
    base=(1/a,Q(1),Q(1),1/(2*t))
    truth=[(Q(1,4)/box[k][1],Q(1,4)/box[k][0]) for k in xy]
    eta=min(theta,Q(1))
    radius=t/(2-t)/(1+eta)
    budget=radius*theta
    c=min(radius,budget)
    target=sum(truth[3])/2
    target_q=max(1/target,2/(1+c)-a/(1-a*c))
    p=(1/(2/(1+c)-target_q),1+c,1+c,1/target_q)
    free=(base[0],1+c,1+c,target)
    R=max(radius,1/t-1/target_q)
    check(1/p[0]+1/p[3]==1/p[1]+1/p[2])
    for act,lim,shared in ((free,radius,False),(p,R,True)):
        worst=0
        for j,x in enumerate(act):
            check(Q(1,2)<=x<=1/t)
            for z in truth[j]:
                worst=max(worst,abs(x-z))
                check((x-z)**2<=(base[j]-z)**2+budget**2)
        check(worst==lim)
        check(relaxed_possible(base,truth,budget,lim,shared))
        check(not relaxed_possible(base,truth,budget,lim-Q(1,10**25),shared))
    check(radius<=R<=6*(2/t)**2*radius)
    if theta==0:
        check(R/radius==(2-t)/(2*t**2))
    if theta==Q(1,2):
        check(R==(12-11*t+2*t**2)/(9*(2-t)))
    if theta>=1:
        check(R==radius)
    return dict(t=str(t),theta=str(theta),kappa=str(2/t),r_m=str(radius),R_m=str(R),
                ratio=str(R/radius),ratio_decimal=float(R/radius))

def summary():
    ts=[Q(i,8) for i in range(17)]+[Q(1,3),Q(49,100),Q(51,100),Q(10)]
    grids=list(product(range(1,6),range(1,6)))+[(1,12),(8,7),(7,8)]
    samples=sum(disp_grid(n,m,g) for n,m in grids for g in ts)
    numbers=[5,6,7,8,9,10,16,31,50,100,1000,10000]
    cases=[metric(Q(1,x),v) for x in numbers for v in ts]
    return dict(grids=len(grids),grid_budgets=len(ts),grid_tests=len(grids)*len(ts),
                grid_pixels=samples,metric_tests=len(cases),two_imaging_checks_per_case=True,
                cases=[r for r in cases if r['t'] in ('1/5','1/10','1/100','1/1000') and
                       r['theta'] in ('0','1/3','1/2','1')])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',type=Path)
    args=parser.parse_args()
    obj=summary()
    data=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if args.write:
        with args.write.open('x',encoding='utf8',newline='\n') as f:
            f.write(data)
    else:
        check(obj==json.loads(Path(__file__).with_name('checks.json').read_text('utf8')))
    print({k:v for k,v in obj.items() if k!='cases'})
