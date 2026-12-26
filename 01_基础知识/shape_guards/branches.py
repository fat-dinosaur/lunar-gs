"""Registered post-hoc support partitions. No labels or individual sample inputs."""
from fractions import Fraction as F
from geometry import N, CENTERS, X, Y, check, disk, diff, np
from limits import extremes, split, solve, certify


def check_keys(records):
    # Do not silently accept a selected subset of the catalogue as the public prior.
    check(set(records)=={(i,r,w) for i in range(25) for r in range(11,14) for w in range(10,13)},
          "incomplete or unexpected shape keys")


def policy(records, p):
    lo,hi,caps = extremes(records)
    a,c,r = split(lo)
    _,d,_ = split(hi)
    u = solve(a,c,d,p)
    certify(u,a,c,d,p)
    m = disk(u)
    check(all(0 <= m[i] <= z[0] for i,z in caps.items()),"conditional means")
    ratio,k = min((F(int(m[i]),pair[1]),i) for i,pair in caps.items())
    return u,dict(ratio=str(ratio), meets_quarter=bool(ratio >= F(1,4)), worst_center=CENTERS[k],
                  moves=int(np.count_nonzero(u)), abs_sum_ticks=int(u.sum()),
                  pair_sum_ticks=int(abs(diff(u)).sum()), min_all25_slack=int(np.min(r-m)))


def probe_ranges(index,r,w):
    """Marginal ranges, allowing a nonzero satellite on the near side."""
    x,y = CENTERS[index]
    return [(w*(r-9+v),w*(r-9+v)+(14-w)*max(v,0)) for v in (16-x,x-16,16-y,y-16)]


def infer(records, lower, upper, plane, authorized=False):
    """Return a guaranteed move in integer ticks, or abstain. Bounds here are absolute heights."""
    if authorized is not True:
        return np.zeros_like(plane), "no authorization"
    check_keys(records)
    for a in (lower,upper,plane):
        check(a.shape == (N,N) and a.dtype == np.int64 and abs(a.astype(float)).max() <= 256,
              "bad grid")
    check(lower <= upper,"empty box")
    p,q,b = int(plane[0,1]-plane[0,0]),int(plane[1,0]-plane[0,0]),int(plane[16,16])
    check(p in {-1,1,-2,2} and q in {-1,1,-2,2} and abs(b)<=16
          and np.array_equal(plane,b+p*(X-16)+q*(Y-16)), "initial plane")
    # A true key survives every marginal-overlap test. Correlations not used are not assumed.
    a,z = (lower-plane).ravel(),(upper-plane).ravel()
    kept = {}
    for sign in (-1,1):
        l,h = (a,z) if sign==1 else (-z,-a)
        group = {k:v for k,v in records.items() if np.all(l<=v[1][:N*N]) and np.all(h>=v[0][:N*N])}
        if group:
            kept[sign] = group
    check(kept,"no feasible shape branch")
    if len(kept)>1:
        return np.zeros_like(plane), "opposite signs remain"
    (sign,group), = kept.items()
    u,info = policy(group,p*sign)
    return sign*u,dict(info,sign=sign,surviving_parameter_keys=len(group))


def compare(records):
    table = {}
    def test(name, predicate):
        branch = {k:v for k,v in records.items() if predicate(*CENTERS[k[0]],k[1])}
        table[name] = {str(p):policy(branch,p)[1] for p in (-2,-1,1,2)}
    test("sign",lambda x,y,r: True)
    for dim in ("x","y"):
        coord = lambda x,y: x if dim=="x" else y
        test(dim+"<=16",lambda x,y,r: coord(x,y)<=16)
        test(dim+">=16",lambda x,y,r: coord(x,y)>=16)
        for value in range(14,19):
            test(dim+"="+str(value),lambda x,y,r: coord(x,y)==value)
    for i,j in CENTERS:
        test(f"({i},{j})",lambda x,y,r: (x,y)==(i,j))
    for j in range(11,14):
        test("R="+str(j),lambda x,y,r:r==j)
    test("R<=12", lambda x,y,r:r<=12)
    test("R>=12", lambda x,y,r:r>=12)
    return table


def two_boxes(records, left, right, plane_slope, *, authorized=False):
    """Use only residual intervals (left/right at x=7,25 and y=16), in ticks.
    The caller must establish shape membership, valid plane and coverage independently.
    """
    zero = np.zeros((33,33),dtype=np.int64)
    if authorized is not True:
        return zero, "no authorization"
    check_keys(records)
    check(isinstance(plane_slope,(int,np.integer)) and not isinstance(plane_slope,bool)
          and int(plane_slope) in (-2,-1,1,2), "unexpected x slope")
    plane_slope = int(plane_slope)
    for box in [left,right]:
        check(len(box)==2 and all(not isinstance(t,bool) and isinstance(t,(int,np.integer)) and abs(int(t))<=512 for t in box)
              and box[0]<=box[1], "invalid interval")
    a,b = map(int,left)
    c,d = map(int,right)
    # A necessary test for consistency, never used to tighten the selected half.
    def overlaps(key):
        (l0,h0),(l1,h1) = probe_ranges(*key)[:2]
        return ((a<=h0 and b>=l0 and c<=h1 and d>=l1)
                or (-b<=h0 and -a>=l0 and -d<=h1 and -c>=l1))
    check(any(overlaps(key) for key in records), "no feasible probe branch")
    # Coarsen to sign + horizontal half-plane. No hidden center or amplitude is supplied.
    sign = 1 if a+c>0 else -1 if b+d<0 else 0
    if not sign:
        return zero, "sum sign unresolved"
    l,h = (a-d,b-c) if sign==1 else (c-b,d-a)
    if l > -20:
        side = -1  # cx <= 16
    elif h < 20:
        side = 1   # cx >= 16
    else:
        return zero, "both halves remain"
    subset = {key:pair for key,pair in records.items() if side*(CENTERS[key[0]][0]-16)>=0}
    u, info = policy(subset,sign*plane_slope)
    return sign*u,dict(info,sign=sign,side=side)
