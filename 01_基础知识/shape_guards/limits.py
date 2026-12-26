"""Exact support functions of the published finite shape family. No sample generator."""
from heapq import heappop, heappush
from itertools import product
from fractions import Fraction as F
from geometry import N,S,B,X,Y,CENTERS,LEAVES,DEN,O as OUT,np,radius,diff,disk,box_disk,check,between

POINTS = N*N
PAIRS = 6*N


def features(a):
    return np.column_stack((a.reshape(len(a),-1),diff(a).reshape(len(a),-1),disk(a)))


def catalogue():
    """Per center/metric/weight, main and offset choices form a Cartesian product."""
    records = {}
    for index,(x,y) in enumerate(CENTERS):
        for square in (False,True):
            d = radius(X-x,Y-y,square)
            p = np.stack([np.clip(r-d,0,r-k) for r,k in product(range(11,14),[2,3])])
            d2 = np.stack([radius(X-x-a,Y-y-b,not square) for a,b in product(range(-3,4),repeat=2)])
            h = np.concatenate([np.maximum(0,r-d2) for r in range(4,7)])
            for a in (p,h):
                check(a.reshape(len(a),-1)[:,OUT[index]] == 0,"annulus")
            p,h = features(p),features(h)
            l,u = h.min(0),h.max(0)
            for r in range(11,14):
                m = p[2*(r-11):2*(r-10)]
                v,g = m.min(0),m.max(0)
                for w in (10,11,12):
                    key = (index,r,w)
                    lo = w*v+(14-w)*l
                    hi = w*g+(14-w)*u
                    if key in records:
                        left,right = records[key]
                        lo,hi = np.minimum(lo,left),np.maximum(hi,right)
                    records[key] = lo,hi
    return records


def extremes(records):
    check(len(records) > 0, "no surviving structure")
    l,h = zip(*records.values())
    caps = {}
    for (i,r,w),(lo,hi) in records.items():
        a,b = caps.get(i,(10**9,-1))
        caps[i] = min(a,int(lo[-25+i])),max(b,int(hi[-25+i]))
    return np.min(l,axis=0),np.max(h,axis=0),caps


def split(a):
    return a[:POINTS].reshape(N,N), a[POINTS:POINTS+PAIRS].reshape(N,6), a[-25:]


def solve(point, pair_lo, pair_hi, p):
    """Greatest magnitudes in residual sign coordinates, p=sign * initial x-slope."""
    out = point.copy()
    for y in range(N):
        edges = [[] for _ in range(N)]
        for i in range(N-1):
            edges[i].append((i+1,B-p))
            edges[i+1].append((i,B+p))
        for k,j in enumerate(LEAVES):
            edges[16].append((j,max(0,int(pair_lo[y,k]))))
            edges[j].append((16,max(0,int(-pair_hi[y,k]))))
        heap = []
        for x in range(N):
            heappush(heap,(int(point[y,x]),x))
        while heap:
            d,i = heappop(heap)
            if d != out[y,i]:
                continue
            for j,cost in edges[i]:
                if d+cost < out[y,j]:
                    out[y,j] = d+cost
                    heappush(heap,(d+cost,j))
    return out


def certify(u, point, pair_lo, pair_hi, p):
    """Independent primal + tight-reachability proof. No shortest path computation."""
    check((0 <= u) & (u <= point), "point")
    check(abs(u)+80 <= 256,"uniform amplitude")
    check(abs(np.diff(u,axis=1)+p) <= B, "row")
    check(between(diff(u),pair_lo,pair_hi), "198 edges")
    hit = u == point
    for _ in range(N):
        gap = np.diff(u,axis=1)+p
        hit[:,1:] |= hit[:,:-1] & (gap == B)
        hit[:,:-1] |= hit[:,1:] & (gap == -B)
        for k,j in enumerate(LEAVES):
            h = u[:,j]-u[:,16]
            hit[:,j] |= hit[:,16] & (h == np.maximum(0,pair_lo[:,k]))
            hit[:,16] |= hit[:,j] & (h == np.minimum(0,pair_hi[:,k]))
    check(hit,"unproven maximum")


def measures(u, truth_max, all_lo):
    v = disk(u)
    check((0 <= v) & (v <= truth_max), "true-center guarantee")
    i = int(v.argmin())
    return dict(min_center_ticks=str(F(int(v[i]),DEN)), argmin_xy=CENTERS[i],
                min_fraction=str(F(int(v[i]),truth_max)),
                meets_quarter=bool(v[i]*4 >= truth_max),
                min_all25_slack_ticks=str(F(int(np.min(all_lo-v)),DEN)),
                moved=int(np.count_nonzero(u)), abs_sum_ticks=int(u.sum()),
                mae_gain_m=str(F(int(u.sum()),S*N*N)),
                contrast_gain_m=str(F(int(abs(diff(u)).sum()),S*PAIRS)),
                center_16_ticks=str(F(int(v[12]),DEN)))


def study(records):
    lo,hi,caps = extremes(records)
    (t0,t1), = set(caps.values())
    a,c,r = split(lo)
    b,d,s = split(hi)
    L,U = box_disk(a,b)
    check(b.max() <= 144,"amplitude")
    info = dict(geometries=25*2*3*2*3*49*3, true_center_ticks=[str(F(v,DEN)) for v in (t0,t1)],
                all25_min_ticks=str(F(int(r.min()),DEN)),
                independent_box_min_ticks=str(F(int(L.min()),DEN)))
    out = {}
    for name,(l,h) in {"marginal":(a[:,LEAVES]-b[:,[16]],b[:,LEAVES]-a[:,[16]]),
                       "joint":(c,d)}.items():
        vals = {}
        for p in (-2,-1,1,2):
            u = solve(a,l,h,p)
            certify(u,a,l,h,p)
            vals[str(p)] = measures(u,t1,r)
        info[name] = vals
        out[name] = u
    info["points_only"] = measures(a,t1,r)
    del info["points_only"]["contrast_gain_m"]
    info["points_only"]["failed_pair_guards"] = int((~between(diff(a),c,d)).sum())
    return info, out



if __name__ == "__main__":
    import json
    print(json.dumps(study(catalogue())[0],indent=2))
