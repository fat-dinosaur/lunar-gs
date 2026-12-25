"""Counterexamples and independent exact sharpness calculations."""
from fixed import F, record
from blur import Filter, bound, integrate_max
from random import Random
from itertools import pairwise, product


def magnitude(a,c,b):
    # Signed quadratic integral when all three Bernstein control values have
    # the same sign. A zero midpoint on an entire flat piece is harmless.
    d = 2*c-(a+b)/2
    assert min(a,b,d) >= 0 or max(a,b,d) <= 0
    return abs(a+d+b)/3


def triangular(n,width):
    # R = 1. Include 0 even for odd n, where the binned apex is not aligned.
    knots = [F(2*i-n,n) for i in range(n+1)]
    def cdf(t):
        if t < -1 or t > 1:
            return F(int(t>0))
        x = (1-abs(t))**2/2
        return x if t <= 0 else 1-x
    def err(t):
        if abs(t) >= 1:
            return F()
        i = int((1+t)*n/2)
        a, b = knots[i:i+2]
        return cdf(t)-((t-a)*cdf(b)+(b-t)*cdf(a))/(b-a)
    def area(knots,fun):
        return sum((r-l)*magnitude(fun(l), fun((l+r)/2), fun(r)) for l,r in pairwise(sorted(knots)))
    points = set(knots)|{F(0)}
    dist = area(points,err)
    sharp = area(points | {x+width for x in points},lambda x:err(x)-err(x-width))/(2*width)
    assert sharp <= dist/width
    if width >= 1:
        assert sharp == dist/width
    if n%2 == 0:
        assert dist == F(2,3*n*n)
    return dict(n=n,w=width,w1=dist,exact_mean=sharp,transport=dist/width)


def multipeak():
    f = Filter([F(i,2) for i in (-3,-1,1,3)], [F(9,20),F(1,20),F(1,2)], -F(1,2),F(1,2))
    g = Filter([-F(1,10), F(1,10)], [F(1)],-F(1,2), F(1,2))

    def piece(k):
        points = [-F(1,4), F(1,4)]+[x for x in k.knots if abs(x)<F(1,4)]
        return sum((b-a)*k((a+b)/2) for a,b in pairwise(sorted(points)))
    actual = piece(g)-4*piece(f)
    args = f, g, F(1), F(), F(), F(-1), F(1), F(4)
    lo,hi = bound(*args,internal=False), bound(*args)
    assert [lo,actual,hi] == [0,F(47,160),F(96,125)]
    # At v=+1 optical displacement points left. Getting this backwards changes K.
    assert (f(F(1)), f(F(-1))) == (F(9,20), F(1,2))
    return dict(endpoint=lo, exact=actual, full=hi, right=f(F(1)),left=f(F(-1)))


def stress():
    rng = Random(320271)
    slack = []
    for i in range(128):
        def filt():
            p = [1+rng.randrange(8) for _ in range(4)]
            k = F(rng.randrange(-3,4),8)
            return Filter([F(x,8) for x in (-7,-5,0,3,6)], [F(v,sum(p)) for v in p], k,k+1)
        f,g = filt(),filt()
        s = F(3 if i%2 else -3,2)
        L, d = F(1,3), F(1,8)
        h = F(rng.randrange(-6,7),8)
        t = F(rng.randrange(-2,3),16)
        p = [F(-1,3),F(0),F(1,3)][(i//2)%3]
        m = 1-s*p
        u = -s*h+t
        lam = F(1+rng.randrange(6),4)
        # Exact fixed affine support in ground coordinates, no inverse interval.
        knots = set(f.knots)|{(v-u)/m for v in g.knots}
        def value(x):
            return m*g(m*x+u)-lam*f(x)
        exact = sum((b-a)*integrate_max([(value(a),value(b))]) for a,b in pairwise(sorted(knots)))
        ub = bound(f,g,s,L,d,h-F(i%3,16),h+F(i%5,16),lam)
        assert ub >= exact
        slack.append(ub-exact)
        if p == t == 0:
            assert exact == bound(f,g,s,F(),F(),h,h,lam)
    return dict(n=len(slack),min=min(slack),max=max(slack),tight=slack.count(0))


def shared():
    e = F(1,8)
    # Bright support [1-e,1+e]. The nominal PSF is a zero shift.
    def pixel(j,shift):
        return max(F(),min(j+1-shift,1+e)-max(j-shift,1-e))
    moving = pixel(0,-e)+pixel(1,e)-pixel(0,0)-pixel(1,0)
    diff = (pixel(0,-e)-pixel(1,-e))-(pixel(0,0)-pixel(1,0))
    assert moving == diff == 2*e
    assert pixel(0,e)+pixel(1,e) == pixel(0,0)+pixel(1,0)
    # A unit point at 1/2 replaced by its central-bin uniform surrogate.
    atomic = [(n,F(1,4*n)) for n in (3,5,9,17)]
    # Density jumps from 3/2 to 1/2 at 1/2. For odd n, the central
    # cell with mean 1 has a triangular CDF excursion.
    jumps = [(n,F(1,8*n*n)) for n in (3,5,9,17)]
    return dict(varying=moving,signed=diff,single_cost=e,atomic_w1=atomic,jump_w1=jumps)


def missing():
    # A cameras 0,-1, L=d=0. Eight unit pixels. Same narrow box in each.
    def response(j,k):
        return Filter([F(-1,64), F(1,64)], [F(1)], j,j+k)
    h = F(1,2)
    z = F()
    worst = None
    for j,a,k,lam,inv in product((-2,-1,0),range(-4,4),(1,2,3),
                                 (F(1,2),F(3,4),F(1),F(9,8)),(0,1)):
        if a+k > 4:
            continue
        threshold = F(3 if inv else 1,4)-lam*k/2-(1+lam*k)/8192
        b = bound(response(a,k),response(j,1),F(-1),z,z,h,h,lam)
        assert threshold <= b
        gap = b-threshold
        worst = gap if worst is None else min(worst,gap)
    # Two source pixels fit in three destination pixels at h=1/2;
    # translation mismatch up to 1/8 loses at most 1/8 unit of integral.
    violation = 2*F(1,2)-3*F(1,4)-F(5,8192)-F(1,8)
    assert violation > 0
    return dict(trials=504,min_slack=worst,new_gap=violation,wrong_interval=[F(3,8),F(5,8)])


if __name__ == "__main__":
    results = [triangular(n,w) for n in (2,4,8,16) for w in (F(1),F(2),F(3))]
    results += [triangular(n,F(1,2)) for n in (4,8,16)]+[triangular(3,F(2))]
    record("optics",dict(orders=results,multi=multipeak(),stress=stress(),block=shared(),missing=missing()))
