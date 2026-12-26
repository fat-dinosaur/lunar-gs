"""Exact independent geometry, open-set, propagation and wrong-physics probes."""
from fixed import F, record
from random import Random
from itertools import product, pairwise
from math import ceil, floor

T = 256


def compare(A,B,a,b,L,da,db,x):
    # Each group consists of left, right, lower mass and upper mass.
    l,r,u,v = A
    c,d,w,y = B
    rates = [(1+b*p)/(1+a*p) for p in (-L,L)]
    m,M = min(rates), max(rates)
    limit = min(M*v+d-c-w, M*(r-l-u)+y)
    def overlap(t):
        # Independent corner test with no division by the baseline.
        def predictions(at):
            P, R = x+a*t, x+b*t
            return [R+g+k*(at-P-h) for h,g,k in product((-da,da),(-db,db),rates)]
        return max(0,min(d-c,m*(r-l),min(predictions(r))-c,d-max(predictions(l))))
    if a == b or min(d-c,m*(r-l)) <= limit:
        return None,None,overlap,limit
    left,right,rounded_l,rounded_r = [],[],[],[]
    for p in [-L,L]:
        # Solve the two strict affine inequalities via intercepts at x=0.
        lower = ((1+a*p)*(c+limit+db)-(1+b*p)*(r-da))/(b-a)
        upper = ((1+a*p)*(d-limit-db)-(1+b*p)*(l+da))/(b-a)
        if a>b:
            lower, upper = upper, lower
        left.append(lower+p*x)
        right.append(upper+p*x)
        rounded_l.append(F(ceil(T*lower)+ceil(T*p*x),T))
        rounded_r.append(F(floor(T*upper)+floor(T*p*x),T))
    l0,r0 = max(left),min(right)
    l1,r1 = max(rounded_l),min(rounded_r)
    assert 0 <= l1-l0 < F(2,T) and 0 <= r0-r1 < F(2,T)
    return (l0,r0),(l1,r1),overlap,limit


def inside(t,span):
    return span is not None and span[0] < t < span[1]


def random_checks():
    rng = Random(320271)
    rows, split, worst, missed = [], 0, F(), 0
    for i in range(192):
        a,b = [(F(-1,2),F(1,2)),(F(0),F(-2,3)),(F(1,4),F(3,4)),(F(1,2),F(1,2))][i%4]
        L = F(rng.randrange(4),9)
        g = F(rng.randrange(4,17),9)
        x = g*rng.randrange(5)
        true = F(rng.randrange(-20,21),11)
        p = rng.choice([-L,F(),L])
        da,db = F(rng.randrange(3),37),F(rng.randrange(3),41)
        step = x+F(rng.randrange(-20,21),19)
        def group(s,shift):
            offset = (s*(true-p*x)+shift)
            j = rng.randrange(5)
            l = (j-F(1,2))*g
            r = l+rng.choice([1,2,4])*g
            # Ground radiance is 1 on the right of a single step.
            light = max(F(),r-max(l,(1+s*p)*step+offset))
            return l,r,light,light
        A,B = group(a,da),group(b,-db)
        for edge in [(A,B,a,b,da,db),(B,A,b,a,db,da)]:
            U,V,u,v,e,f = edge
            exact,rounded,overlap,limit = compare(U,V,u,v,L,e,f,x)
            assert not inside(true,exact) and not inside(true,rounded)
            assert overlap(true) <= limit
            test = {true, F(), F(1,2),F(-1,2)}
            if exact:
                test.update((*exact,*rounded))
                test.update((l+r)/2 for l,r in pairwise(sorted(test)))
                if exact[0] < exact[1]:
                    split += 1
                    worst = max(worst, rounded[0]-exact[0],exact[1]-rounded[1])
                    missed += int(rounded[0] >= rounded[1])
            for t in test:
                assert u == v or (overlap(t)>limit) == inside(t,exact)
                assert not inside(t,rounded) or inside(t,exact)
            rows.append((i,len(test)))
    assert split > 10 and worst > F(1,T)
    return dict(pairs=len(rows), probes=sum(z for i,z in rows), nonempty=split,
                max_inward_m=worst, collapsed=missed)


def intervals(obs,scales):
    def blocks(row):
        for w in scales:
            for i in range(len(row)+1-w):
                t = sum(row[i:i+w],F())
                yield i-F(1,2),i+w-F(1,2),t,t
    cuts = []
    for k in (0,1):
        for s,t in product(blocks(obs[k]),blocks(obs[1-k])):
            _,span,_,_ = compare(s,t,F(k),F(1-k),F(),F(),F(),F())
            if span and span[0]<span[1]:
                cuts.append(span)
    return cuts


def left_points(cuts,H):
    # Exact arrangement of all open intervals, including touching endpoints
    assert all((T*t).denominator == 1 for c in cuts for t in c)
    knots = sorted({-H,H}|{t for c in cuts for t in c if -H<t<H})
    kept = lambda x: not any(inside(x,c) for c in cuts)
    out = []
    for x in knots:
        if kept(x):
            if out and kept((out[-1][1]+x)/2) and not any(out[-1][1]<t<x for t in knots):
                out[-1] = out[-1][0],x
            else:
                out.append((x,x))
    return out


def small():
    z = F()
    obs = [[F(1,2)]*3,[F(1,4)]*3]
    few,allgroups = [left_points(intervals(obs,scales),F(3)) for scales in ((1,2),(1,2,3))]
    covered = lambda t,spans:any(a<=t<=b for a,b in spans)
    assert covered(F(1,2),few) and not covered(F(1,2),allgroups) and covered(F(3),allgroups)
    # Degenerate equalities: exclusion must retain the sole common point.
    assert left_points([(F(-2),z),(z,F(2))],F(1)) == [(z,z)]
    # Area example. Continuous trapezoid on [1/2,3/2] with two ramps of width 1/8.
    # t=min(4*abs(y),1), y uniform over a unit row.
    # Integrate remaining mass R(t) by reversing order. Symmetry gives half.
    total = 1-F(1,8)
    center = total/2/2
    other = total-center
    obs = [[z,total,z],[z,center,other]]
    surrogate = 1-F(1,16)-center
    assert F(1,8)<1-surrogate<F(7,8)
    bad = left_points(intervals(obs,(1,2)),F(1))
    assert covered(surrogate,bad) and min(a for a,b in bad) > F(1,2)
    return dict(ordinary=few,extra3=allgroups,area=obs,one_d=bad,one_d_height=surrogate,
                center_height=z,step=F(1,2))


def chain():
    rng = Random(320271)
    checked, actions = 0, 0
    # All half-ticks: even for closed endpoints and odd for open slots.
    # Compare two sweeps against exhaustive path enumeration on three nodes.
    for _ in range(100):
        data = []
        for _ in range(3):
            spans = [sorted([rng.randint(-2,2)*2,rng.randint(-2,2)*2]) for _ in range(2)]
            data.append({j for a,b in spans for j in range(a,b+1)})
        hop = rng.choice([0,2,4])
        good = [set() for _ in data]
        for path in product(*data):
            if all(abs(u-v)<=hop for u,v in pairwise(path)):
                for dest,t in zip(good,path):
                    dest.add(t)
        for i,j in [(0,1),(1,2),(2,1),(1,0)]:
            data[j] = {x for x in data[j] if any(abs(x-y)<=hop for y in data[i])}
        assert data == good
        checked += 1
        for pts in good:
            if not pts:
                continue
            a,b = min(pts),max(pts)
            for z,c in product(range(-5,6),repeat=2):
                decision = min(a,c) if z<min(a,c) else max(b,c) if z>max(b,c) else z
                actions += int(decision != z)
                for t in pts:
                    assert abs(t-z)-abs(t-decision) == abs(z-decision)
                    assert (t-z)**2-(t-decision)**2 >= (z-decision)**2
    return dict(paths_checked=checked,moves=actions)


if __name__ == "__main__":
    record("boxes",dict(bounds=random_checks(),tiny=small(),chain=chain()))
