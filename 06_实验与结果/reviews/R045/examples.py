"""Exact attacks at 1/64 m, using raw scalar losses rather than an LP solver."""
from itertools import product
from check import graph, move, signmerge, record, brute
import sys

DEN = 64
S = 16
N = 33
C = 16
STAR = tuple((C,C+j) for r in (4,8,12) for j in (-r,r))
ZERO = (0,)*N
MEAN = ((12,16,20),)


def line(other,items):
    return tuple(items.get(i,other) for i in range(N))


def boxes(other,items):
    return tuple(v if type(v)==tuple else (v,v) for v in line(other,items))


def scalar_ok(x,z,a,b,q):
    # Check the loss or closed segment directly at both endpoints.
    for t in (a,b):
        if q==1 and (x-z)*(x-t)>0:
            return False
        if q==2 and abs(x-t)>abs(z-t):
            return False
    return True


def failures(x,z,B,pairs=STAR,q=1,slope=S,means=()):
    bad=[]
    for i,(a,s,(l,u)) in enumerate(zip(x,z,B,strict=True)):
        if abs(a)>4*DEN or not scalar_ok(a,s,l,u,q):
            bad.append(("point",i))
    for i,j in pairs:
        if not all(scalar_ok(x[j]-x[i],z[j]-z[i],v-u,v-u,q)
                   for u,v in product(B[i],B[j])):
            bad.append(("difference",i,j))
    for i,j,k in means:
        # Twice the signed mean contrast. No half-tick rounding.
        if not all(scalar_ok(x[i]+x[k]-2*x[j],z[i]+z[k]-2*z[j],v,v,q)
                   for v in (a+c-2*b for a,b,c in product(B[i],B[j],B[k]))):
            bad.append(("mean",i,j,k))
    for i in range(len(x)-1):
        if abs(x[i]-x[i+1])>slope:
            bad.append(("slope",i,i+1))
    return bad


def all_truths_ok(B):
    return all(max(v_i-l_j,v_j-l_i)<=S for (l_i,v_i),(l_j,v_j) in zip(B,B[1:]))


def original_line():
    # Opposite signs, both the old and the true adjacent slope exactly tight.
    z = line(0,{14:-8,15:8})
    B = boxes(0,{14:8,15:-8})
    p = line(0,{14:8,15:8})
    r = line(0,{14:-8,15:-8})
    g = signmerge(z,p,r)
    assert all_truths_ok(B) and not any(failures(v,z,B) for v in (z,p,r,g))
    assert g==tuple(a for a,b in B)
    assert graph(z,B,STAR,S,1,DEN)[2:]==(g,[])
    return dict(z=z,A=p,B=r,join=g)


def twofold():
    # Every point of this non-degenerate two-cell subbox is slope feasible.
    # Both active sites 14 and 15 lie outside the six prescribed leaf indices.
    B = boxes(0,{14:(6,8),15:(-8,-6)})
    assert all_truths_ok(B)
    p = line(0,{14:12,15:-4})
    r = line(0,{14:4,15:-12})
    assert all(not failures(x,ZERO,B,q=2) for x in (p,r))
    w = signmerge(ZERO,p,r)
    assert failures(w,ZERO,B,q=2)==[("slope",14,15)]
    assert not failures(w,ZERO,B,q=2,slope=24)
    assert graph(ZERO,B,STAR,S,2,DEN)[2]==w
    ans = []
    for i,j in product(range(13),repeat=2):
        x = line(0,{14:i,15:-j})
        if not failures(x,ZERO,B,q=2):
            ans.append((i,j))
    optimum = max(map(sum,ans))
    optimal = sorted(a for a in ans if sum(a)==optimum)
    nearest = tuple(map(min,zip(*optimal)))
    assert optimum==16 and nearest==(4,4) and nearest not in optimal
    # Onefold is different. The nearest endpoints may be used simultaneously.
    h = graph(ZERO,B,STAR,S,1,DEN)[2]
    assert h[14:16]==(6,-6) and not failures(h,ZERO,B)
    return dict(box=B,A=p,B_action=r,join=w,optimal_lengths=optimal,
                nearest_lengths=nearest,maximum=optimum,onefold=h)


def protected_difference():
    # Every cell value lies between 4 and 8 ticks, except the fixed leaf at 12.
    B = boxes(8,{12:4,20:(4,8)})
    assert all_truths_ok(B)
    _,_,g,bad = graph(ZERO,B,STAR,S,1,DEN)
    assert not bad
    star = {C,*[j for _,j in STAR]}
    assert g==line(8,{i:4 for i in star})
    other = tuple(0 if i==12 else a for i,a in enumerate(g))
    assert not failures(g,ZERO,B) and not failures(other,ZERO,B)
    for u in (4,5,6,7,8):
        t = line(8,{12:4,20:u})
        assert move(g,t)+4==move(other,t)
        def loss(x):
            return abs(x[12]-x[C]-(t[12]-t[C]))
        assert loss(g)==4 and loss(other)==0 and loss(ZERO)==4
    return dict(box=B,direct=g,other=other,cell_L1_benefit=4,difference_L1_cost=4)


def mean_failure():
    # Keep the full signed dictionary. Add just one of its two-sided averages.
    B = boxes(8,{8:(4,8),12:12,20:4})
    assert all_truths_ok(B)
    p = line(4,{12:8,20:0})
    r = line(4,{})
    w = signmerge(ZERO,p,r)
    assert all(not failures(x,ZERO,B,means=MEAN) for x in (p,r))
    assert not failures(w,ZERO,B)
    assert failures(w,ZERO,B,means=MEAN)==[("mean",12,16,20)]
    # Since d_8 may be zero, v_C=v_8<=4. Any upper bound would have
    # v_12>=8 and v_20>=4, which gives v_12+v_20>2*v_C.
    assert w[12]+w[20]>2*B[8][0]
    return dict(box=B,A=p,B_action=r,join=w,excess_twice_mean=w[12]+w[20]-2*w[16])


def local():
    z = (0,0)
    pair = ((0,1),)
    B = ((16,16),(-16,-16))
    ans = brute(z,B,pair,S,1,DEN)
    p,r=(16,0),(0,-16)
    assert p in ans and r in ans and signmerge(z,p,r) not in ans
    assert all(x in brute(z,B,pair,32,1,DEN) for x in (p,r,(16,-16)))
    # Disjoint truth and slope, yet per-edge support and join closure.
    T = ((24,24),(-8,8),(-24,-24))
    assert not any(abs(24-c)<=S and abs(c+24)<=S for c in range(-8,9))
    assert abs(24-8)<=S and abs(-24+8)<=S
    _,_,g,bad = graph((0,0,0),T,(),S,1,DEN)
    assert not bad and g==(16,0,-16)
    # No individual support for the opposite edge 0,1, but a tie to
    # cell 2 makes its left end unable to move. Only a sufficient check.
    T2 = ((16,16),(-16,-16),(0,16))
    _,_,w,bad = graph((0,0,0),T2,((0,2),),S,1,DEN)
    assert not bad and w==(0,-16,0)
    return dict(no_support=dict(box=B,A=p,B_action=r),
                edge_only=dict(box=T,greatest=g),not_necessary=dict(box=T2,greatest=w))


def scale_and_slack():
    # t=(8,-8), endpoint difference 16. Test mixed multipliers without slope.
    t=(8,-8)
    p,r=(8,0),(0,-16)
    def mixed(x):
        return (scalar_ok(x[0],0,t[0],t[0],1) and scalar_ok(x[1],0,t[1],t[1],2)
                and scalar_ok(x[0]-x[1],0,16,16,1))
    assert mixed(p) and mixed(r) and not mixed(signmerge((0,0),p,r))
    # A one-tick enlargement of the permissible movement at both cells.
    a,b=(9,0),(0,-9)
    def slack(x):
        return 0<=x[0]<=9 and -9<=x[1]<=0 and abs(x[0]-x[1])<=16
    assert slack(a) and slack(b) and not slack((9,-9))
    # No slope. A twofold farthest move need not minimize true error.
    assert scalar_ok(16,0,8,8,2) and scalar_ok(8,0,8,8,2)
    assert abs(16-8)>abs(8-8)
    return dict(mixed=(p,r),slack=(a,b),overshoot_cell=dict(t=8,far=16,closer=8))


def main():
    assert sys.argv[1:] in ([],["--record"])
    obj = dict(ticks_per_m=DEN,star=STAR,reverse_binding=original_line(),
               q2_tie=twofold(),difference=protected_difference(),extra_mean=mean_failure(),
               support=local(),misc=scale_and_slack())
    record("examples.json",obj)
    print("33-column stars, binding slopes, optimum ties, mean, support, slack OK")


if __name__=="__main__":
    main()
