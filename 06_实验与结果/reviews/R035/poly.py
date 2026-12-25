"""Exact elimination in a chain of overlapping triples by convex polygons."""
from fixture import F, np, save, bind
from itertools import combinations, product
from math import floor,ceil
from random import Random

Q = 4096
UNIT = [(F(x),F(y)) for x,y in ((0,0),(Q,0),(Q,Q),(0,Q))]


def cross(o,a,b):
    return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])


def hull(ps):
    def lower(points):
        s = []
        for p in points:
            while len(s)>1 and cross(s[-2],s[-1],p)<=0:
                s.pop()
            s.append(p)
        return s
    pts = sorted(set(ps))
    if len(pts)<=1:
        return pts
    return lower(pts)[:-1]+lower(reversed(pts))[:-1]


def clip(p,fun):
    # Include the boundary, even if the result is a point or a segment.
    out = []
    for v,w in zip(p,p[1:]+p[:1]):
        a,b = fun(v),fun(w)
        if a >= 0:
            out.append(v)
        if (a>0>b) or (a<0<b):
            out.append(tuple(x+(y-x)*a/(a-b) for x,y in zip(v,w)))
    return hull(out)


def intersect(p,b):
    if not p or not b:
        return []
    if len(b)<3:
        for i in (0,1):
            p = clip(p,lambda v:v[i]-min(x[i] for x in b))
            p = clip(p,lambda v:max(x[i] for x in b)-v[i])
    for u,v in zip(b,b[1:]+b[:1]):
        p = clip(p,lambda x:cross(u,v,x))
    return p


def prefix(codes):
    polys = [UNIT]
    for cj in codes:
        # Take the affine image for both endpoint errors, then its convex hull.
        # The next coordinate is independent of the history at fixed (u,v).
        points = [(v,8*(F(int(cj))+e)-u-6*v) for u,v in polys[-1] for e in (-1,1)]
        p = clip(hull(points),lambda v:v[1])
        p = clip(p,lambda v:Q-v[1])
        if not p:
            return None
        polys.append(p)
    return polys


def exact(row):
    n = len(row)
    left = prefix(row)
    if left is None:
        return None
    right = prefix(row[::-1])
    assert right
    limits = []
    for j in range(n):
        both = intersect(left[j],hull((y,x) for x,y in right[n-j]))
        assert both
        limits.append((min(y for x,y in both),max(y for x,y in both)))
    return limits


def brute(row):
    # Independent check for 1-3 pixels. Eliminate halos, intersect vertices
    # of the remaining box with both bounds of every observation slab.
    n = len(row)
    equations = []
    for j,c in enumerate(row):
        unit = [F(k==j) for k in range(n)]
        w = [F(6 if j==k else int(abs(k-j)==1)) for k in range(n)]
        equations.extend([(unit,F()),(unit,F(Q)),(w,8*(F(c)-1)-Q*((j==0)+(j==n-1))),(w,8*(F(c)+1))])
    vertices = []
    for chosen in combinations(equations,n):
        a = [u+[v] for u,v in chosen]
        for k in range(n):
            ix = next((j for j in range(k,n) if a[j][k]),None)
            if ix is None:
                break
            a[ix],a[k] = a[k],a[ix]
            a[k] = [t/a[k][k] for t in a[k]]
            for j in range(n):
                if j!=k:
                    a[j] = [x-a[j][k]*v for x,v in zip(a[j],a[k])]
        else:
            x = [u[-1] for u in a]
            if all((sum(a*b for a,b in zip(w,x))-z)*(-1)**j>=0 for j,(w,z) in enumerate(equations)):
                vertices.append(x)
    return [(min(v),max(v)) for v in zip(*vertices)] if vertices else None


def test_poly():
    n = 0
    for k in (1,2,3):
        for c in product((0,1,2048,4096),repeat=k):
            assert exact(c)==brute(c),c
            n += 1
    return n


def constant(c):
    return np.broadcast_to(np.asarray(c,np.int32),(2,33,33)).copy()


def evaluate(target):
    rng = Random(350271)
    rows = [[x]*33 for x in (-1,0,1,2048,4095,4096,4097)]
    for i in range(59):
        x = [F(rng.choice([0,1,Q-1,Q,rng.randrange(Q)])) if i%3 else F(rng.randrange(7*Q),7)
             for j in range(35)]
        rows.append([min(Q,max(0,floor((a+6*b+c)/8)+rng.randrange(2)))
                     for a,b,c in zip(x,x[1:],x[2:])])
    pred = target.box_bounds(np.asarray(rows,np.int32).reshape(2,33,33))[1]
    out = []
    for i,row in enumerate(rows):
        spans = exact(row)
        assert spans
        lo,hi = (arr.reshape(-1,33)[i].tolist() for arr in pred)
        over = []
        for j,(a,b) in enumerate(spans):
            assert lo[j] <= a <= b <= hi[j]
            over.append(floor(a)-lo[j]+hi[j]-ceil(b))
        out.append(dict(i=i,max_width_excess=max(over),exact_integer_hulls=over.count(0),
                        widths=[(spans[j],(lo[j],hi[j])) for j in (0,16,32)] if i<7 else []))
    return out


def challenge(target):
    # Clipped, nearly impossible sensor fields. Compare admission before geometry.
    # Call the actual public bounds function for each 33-column row independently.
    cases = []
    family = [[0,a]+[b]*31 for a in (1,2,3,10,18,31,63,127,251,507) for b in (0,1,32,1024,2048,4096)]
    family += [[0,0,k]+[2048]*30 for k in range(220,310,2)]
    family += [[0,k]+[2048]*31 for k in range(200,321)]
    family += [[4096 if i%2 else 0 for i in range(33)]]
    for row in family:
        ok = bool(prefix(row))
        try:
            got = target.box_bounds(constant(row))[1]
            kept = True
        except target.Inconsistent:
            kept = False
        assert kept or not ok
        cases.append((ok,kept,row))
    false = [r for t,k,r in cases if not t and k]
    return dict(tested=len(cases),feasible=sum(a for a,b,c in cases),retained=sum(b for a,b,c in cases),
                undetected=len(false),example=false[:1])


if __name__ == "__main__":
    inverse,_ = bind()
    n = test_poly()
    rows = evaluate(inverse)
    attacks = challenge(inverse)
    print("poly",n,sum(r["exact_integer_hulls"] for r in rows),max(r["max_width_excess"] for r in rows),attacks)
    save("poly",dict(tiny=n,rows=rows,attacks=attacks))
