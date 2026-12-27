"""Exact nonlinear pure-LS cycles. Proof by interval contraction, not a near-return test."""
from pathlib import Path
from itertools import combinations
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from interval import (I,S,SOURCE,ONE,TWO,R,add,sub,mul,dot,norm,need,number,exp_pos,third,emit)
from verify import remainder

CENTRES = {1: ("16.361307644391545","26.937481585340727"),
          -1: ("14.963348017327055","-28.11358845085686")}
COUNTS = {1: (29,53,51), -1: (29,50,55)}
# Search hints only. Endpoints of affine interpolation of symmetric matrices.
QUADS = {1: ((".66245","1.27679",".56956"),(".61848",".75892",".67148")),
        -1: ((".46552","-1.29335",".70552"),(".49938","-.77372",".53125"))}
AT578 = {1: (".61926",".76880",".66992"), -1: (".49867","-.78363",".53404")}
EYE = ((I(1),I(0)),(I(0),I(1)))
RAD = I(".00000001")
LIMIT = I(".04")
U578 = I(".578")


def path(sign):
    turns = [(1,0),(1,2),(0,2)]
    return [(i,j) for sides in (turns,[(j,i) for i,j in turns])
            for (i,j),n in zip(sides,COUNTS[sign],strict=True) for _ in range(n)]


def intersect(x,y):
    return I.raw(max(x.l,y.l),min(x.h,y.h))


def hit(ray,a):
    # Every true height is in [0,2]. Interval propagation cannot remove it.
    h = I(0,2)
    for _ in range(16):
        x = add(ray,mul(h,a))
        h1 = intersect(h,2/exp_pos((x[0].sq()+x[1].sq())/2048))
        if (h1.l,h1.h)==(h.l,h.h):
            break
        h = h1
    x = add(ray,mul(h,a))
    p = mul(-h/1024,x)
    return h,p


def transport(sign,origin,derivatives,sites=None):
    beams = (ONE,TWO,third(U578,sign))
    ray = origin
    jac = EYE
    points = []
    radii = [norm(ray)]
    for i,j in path(sign):
        a = beams[i].a
        d = sub(a,beams[j].a)
        h,p = hit(ray,a)
        if sites is not None:
            sites[0].append(ray)
            sites[1].append(add(ray,mul(h,a)))
        if derivatives:
            # D(P_j P_i^{-1})=I + d p^T/(1-a.p), in row notation.
            den = 1-dot(a,p)
            need(den.l>0,"inverse")
            row = add(mul(p[0]/den,jac[0]),mul(p[1]/den,jac[1]))
            jac = tuple(add(r,mul(q,row)) for r,q in zip(jac,d,strict=True))
            points.append((i,j,p))
        ray = add(ray,mul(h,d))
        radii.append(norm(ray))
    return sub(ray,origin),jac,points,max(r.h for r in radii)


def certify_cycle(sign):
    centre = tuple(map(I,CENTRES[sign]))
    square = tuple(t+I.raw(-RAD.h,RAD.h) for t in centre)
    defect,_,_,_ = transport(sign,centre,False)
    sites = ([],[])
    _,jac,points,rmax = transport(sign,square,True,sites)
    # G(x)=(x+T(x))/2, with T the entire return map.
    k = max((sum(map(abs,add(row,e)))/2).h for row,e in zip(jac,EYE,strict=True))
    rho = max((abs(d)/2).h for d in defect)
    need(k<S and rho+(I.raw(k,k)*RAD).h<RAD.l,"no certified fixed point")
    need(rmax<I(40).l,"field")
    need(all(sum((i==a)-(j==a) for i,j,p in points)==0 for a in range(3)),"gains")
    stats = dict(centre=CENTRES[sign],counts=COUNTS[sign],steps=len(points),
                 box_radius=number(RAD.h),slope_bound=number(k),
                 half_defect_bound=number(rho),ray_radius_bound=number(rmax))
    for label,rows in zip(("rays","cap"),sites,strict=True):
        # Infinity-norm distance between boxes, lower bound in m.
        spacing = min(max(0,max(max(a.l-b.h,b.l-a.h) for a,b in zip(x,y,strict=True)))
                      for x,y in combinations(rows,2))
        need(spacing>0,"repeated site")
        stats[label+"_spacing"] = number(spacing)
    return points,stats


def log1m(x):
    """log(1-x) on |x|<1 via ten terms, with absolute tail enclosure."""
    v = abs(x)
    need(v.h<S,"log")
    p = x
    f = I(0)
    for n in range(1,11):
        f -= p/n
        p *= x
    tail = (abs(p)/(11*(1-v))).h
    return f+I.raw(-tail,tail)


def photo(beam,p):
    return log1m(dot(beam.b,p))-log1m(dot(beam.w,p))


def evaluate(points,sign):
    beams = ONE,TWO
    old = I(0)
    pending = []
    for i,j,p in points:
        for beam,m in ((i,1),(j,-1)):
            if beam==2:
                pending.append((m,p))
            else:
                old += m*photo(beams[beam],p)

    def gap(t):
        beam = third(t,sign)
        signed = old+sum(m*photo(beam,p) for m,p in pending)
        return -signed/len(points)

    return gap


def cover(lo,hi,accept,depth=0):
    v,ok = accept(I.raw(lo,hi))
    if ok:
        return [[number(lo),number(hi),number(v)]]
    mid = (lo+hi)//2
    need(depth<14 and lo<mid<hi,("failure",depth,lo,hi,v))
    return cover(lo,mid,accept,depth+1)+cover(mid,hi,accept,depth+1)


def fixed_upper(t,sign,coeff=None):
    """Pure LS, fixed third geometry only. Upper bound on max log spread."""
    if coeff is None:
        lower,upper = (tuple(map(I,triple)) for triple in QUADS[sign])
        coeff = add(lower,mul((t-".47")/".11",sub(upper,lower)))
    x,y,z = coeff
    def H(a):
        return dot((x,y),a),dot((y,z),a)
    def bound(i,j):
        slope = R*norm(sub(sub(i.g,j.g),H(sub(i.a,j.a))))
        rem = remainder(i.b,j.b)+remainder(i.w,j.w)
        shift = abs(dot(i.a,H(i.a))-dot(j.a,H(j.a)))/512
        return slope+rem+shift
    return max(bound(i,j).h for i,j in combinations((ONE,TWO,third(t,sign)),2))


def run():
    out = {"vectors":SOURCE}
    for sign in (1,-1):
        points,stats = certify_cycle(sign)
        gap = evaluate(points,sign)
        def low(t):
            v = gap(t).l
            return v,v>LIMIT.h
        def high(t):
            v = fixed_upper(t,sign)
            return v,v<LIMIT.l
        lo = cover(I(".35").l,I(".42").h,low)
        hi = cover(I(".47").l,I(".58").h,high)
        mid = gap(U578)
        beams = (ONE,TWO,third(U578,sign))
        lin = -sum(dot(sub(beams[i].g,beams[j].g),p) for i,j,p in points)/len(points)
        stats.update(cycle_578=(mid/LIMIT).pair(),cycle_linear_578=(lin/LIMIT).pair())
        upper = fixed_upper(U578,sign,tuple(map(I,AT578[sign])))
        lower_s,upper_s = (mid/LIMIT).l,(I.raw(upper,upper)/LIMIT).h
        need(lower_s>I(".5").h and upper_s<I(".6").l,".578 bounds")
        stats.update(low_cells=lo,high_cells=hi,gap_350=gap(I(".35")).pair(),
                     gap_420=gap(I(".42")).pair(),gap_578=mid.pair(),
                     norm_578=[number(lower_s),number(upper_s)],Q578=AT578[sign],
                     Qend=QUADS[sign])
        out[str(sign)] = stats
    return {"orbit.json":out}


if __name__=="__main__":
    emit(run())
