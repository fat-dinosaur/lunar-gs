"""R045. Exact finite checks without imports from any project algorithm.

Coordinates in this file are integer ticks. Every case declares ticks per metre.
Graph bounds use signed displacements. The independent finite checks use
absolute heights, closed segments, and the original absolute errors instead.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions required")


def edges(n):
    return tuple((i,i+1) for i in range(n-1))


def signmerge(z,x,y,far=True):
    assert len(z)==len(x)==len(y)
    assert all((a-s)*(b-s)>=0 for s,a,b in zip(z,x,y))
    return tuple(a if (abs(a-s)>=abs(b-s))==far else b for s,a,b in zip(z,x,y))


def move(z,x):
    return sum(abs(a-b) for a,b in zip(z,x,strict=True))


def interval(base,l,u,q):
    return q*min(0,u-base), q*max(0,l-base)


def constraints(z,B,pairs,slope,q,den):
    n = len(z)
    limits = []
    for i,(l,u) in enumerate(B):
        a,b = interval(z[i],l,u,q)
        limits.append((n,i,max(a,-4*den-z[i]),min(b,4*den-z[i])))
    for i,j in pairs:
        a,b = interval(z[j]-z[i],B[j][0]-B[i][1],B[j][1]-B[i][0],q)
        limits.append((i,j,a,b))
    if slope is not None:
        for i,j in edges(n):
            base = z[j]-z[i]
            limits.append((i,j,-slope-base,slope-base))
    return limits


def graph(z,B,pairs,slope,q,den):
    n = len(z)
    limits = constraints(z,B,pairs,slope,q,den)
    cap = (1+max(max(abs(l),abs(u)) for i,j,l,u in limits))*(n+2)
    D = [[0 if i==j else cap for j in range(n+1)] for i in range(n+1)]
    for i,j,a,b in limits:
        assert a<=0<=b
        D[i][j]=min(D[i][j],b)
        D[j][i]=min(D[j][i],-a)
    # Small reference only. All-pairs closure, no optimization package.
    for k,d in enumerate(D):
        for line in D:
            base = line[k]
            for j,c in enumerate(d):
                if base+c<line[j]:
                    line[j]=base+c
    lo = tuple(v-D[i][n] for i,v in enumerate(z))
    hi = tuple(v+D[n][i] for i,v in enumerate(z))
    g = signmerge(z,lo,hi)

    def failures(x):
        v = [a-b for a,b in zip(x,z)]+[0]
        return [(i,j,a,v[j]-v[i],b) for i,j,a,b in limits if not a<=v[j]-v[i]<=b]
    assert not failures(lo) and not failures(hi)
    return lo,hi,g,failures(g)


@lru_cache(None)
def levels(base,l,u,q,den):
    def safe(x):
        if q==1:
            return all((x-base)*(x-t)<=0 for t in range(l,u+1))
        assert q==2
        return all(abs(x-t)<=abs(base-t) for t in range(l,u+1))
    return tuple(x for x in range(-4*den,4*den+1) if safe(x))


@lru_cache(None)
def diff_ok(base,x,bi,bj,q):
    for a,b in product(set(bi),set(bj)):
        t = b-a
        if q==1 and (x-base)*(x-t)>0:
            return False
        if q==2 and abs(x-t)>abs(base-t):
            return False
    return True


def brute(z,B,pairs,slope,q,den):
    # Endpoints suffice for a difference row: linear test in t (squared
    # absolute-error difference in q=2). Enumerate every integer action.
    choices = [levels(s,l,u,q,den) for s,(l,u) in zip(z,B,strict=True)]
    ans = set()
    for x in product(*choices):
        if slope is not None and any(abs(a-b)>slope for a,b in zip(x,x[1:])):
            continue
        if all(diff_ok(z[j]-z[i],x[j]-x[i],B[i],B[j],q) for i,j in pairs):
            ans.add(x)
    assert z in ans
    return ans


def profile_ok(x,b):
    return all(abs(a-c)<=b for a,c in zip(x,x[1:]))


def properties(z,B,b):
    supports = [max(l-v,r-u)<=b for (l,u),(r,v) in zip(B,B[1:])]
    feasible = any(profile_ok(t,b) for t in product(*(range(l,u+1) for l,u in B)))
    # Existence checked on integer ticks. Here it also decides the continuous
    # intervals by integrality of one-dimensional difference constraints.
    entire = all(max(u-r,v-l)<=b for (l,u),(r,v) in zip(B,B[1:]))
    simple = all(not ((l>zi and v<zj and l-v>b) or
                      (r>zj and u<zi and r-u>b))
                 for zi,zj,((l,u),(r,v)) in zip(z,z[1:],zip(B,B[1:])))
    assert not feasible or all(supports)
    assert not all(supports) or simple
    return feasible,all(supports),entire,simple


def check_case(count,z,B,pairs,slope,q,den,props):
    truth,local,entire,simple = props
    if slope is None:
        truth=local=entire=simple=True
    ans = brute(z,B,pairs,slope,q,den)
    lo,hi,g,bad = graph(z,B,pairs,slope,q,den)
    assert lo in ans and hi in ans
    assert g==tuple(max(col,key=lambda t:abs(t-s)) for col,s in zip(zip(*ans),z))
    assert (g in ans)==(not bad)
    vals = {(move(z,x),x) for x in ans}
    opt = max(vals)[0]
    best = [x for v,x in vals if v==opt]
    closest = tuple(min(col,key=lambda t:abs(t-s)) for col,s in zip(zip(*best),z))
    assert closest in ans
    least = closest in best
    assert least==(len(best)==1)  # for the strictly positive total movement
    if not bad:
        assert best==[g]
    if slope is None or (simple and q==1):
        assert not bad
    failures = 0
    for a,c in combinations_with_replacement(ans,2):
        w = signmerge(z,a,c)
        failures += (w not in ans)
        assert signmerge(z,a,c,False) in ans
    assert bool(failures)==bool(bad)
    if q==1 and not bad:
        # All permitted truth endpoints, all feasible actions.
        for x in ans:
            for i,(l,u) in enumerate(B):
                for t in (l,u):
                    assert abs(x[i]-t)-abs(g[i]-t)==abs(x[i]-g[i])
    count.update(cases=1,actions=len(ans),pairs=len(ans)*(len(ans)+1)//2,
                 violating_pairs=failures,no_greatest=int(bool(bad)),
                 ties_without_closest=int(not least))
    for k,yes in (("admissible",truth),("whole_box",entire),
                  ("edge_support",local),("opposite_support",simple)):
        count[k]+=int(yes)
        count[k+"_fail"]+=int(yes and bool(bad))
        count[k+"_ties"]+=int(yes and not least)


def sweep(n):
    radius = 2 if n==2 else 1
    tick = 4*radius
    line = tuple(range(-radius,radius+1))
    boxes = list(combinations_with_replacement(line,2))
    groups = {"point":(),"edge":((0,1),)} if n==2 else {
        "end":((0,2),),"star":((0,1),(0,2))}
    counts = {}
    starts = [z for z in product(line,repeat=n) if profile_ok(z,radius)]
    for B in product(boxes,repeat=n):
        for z in starts:
            props = properties(z,B,radius)
            for bank,pairs in groups.items():
                for slope in (None,radius):
                    for q in (1,2):
                        key = f"n{n}_{bank}_" + ("slope" if slope else "free")+f"_q{q}"
                        count = counts.setdefault(key,Counter())
                        check_case(count,z,B,pairs,slope,q,tick,props)
    assert all(r["cases"]==len(starts)*len(boxes)**n for r in counts.values())
    return dict(ticks_per_m=tick,boxes_per_cell=len(boxes),valid_starts=len(starts),
                signed_pairs=groups,counts=counts)


def record(name,data):
    dst = HERE/name
    raw = (json.dumps(data,indent=2,sort_keys=True)+"\n").encode()
    if sys.argv[1:]==["--record"] and not dst.exists():
        with dst.open("xb") as f:
            f.write(raw)
    assert dst.read_bytes()==raw,name
    print(name,sha256(raw).hexdigest(),flush=True)


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--record"])
    results = {}
    for n in (2,3):
        results[n]=sweep(n)
        print(n,"cells",flush=True)
        for k,r in results[n]["counts"].items():
            print(k,*(r[v] for v in ("cases","pairs","no_greatest","admissible_fail",
                   "whole_box_fail","admissible_ties")),flush=True)
    record("sweep.json",results)
