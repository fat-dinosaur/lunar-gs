"""Necessary half-step tests on a pixel patch. All thresholds rounded out."""
from fractions import Fraction as Q
from operator import index

# m -> [(negative limit, noise), (positive limit, noise)].
TABLE={
    1:((".022955642","1.385797"),(".013937403","4.109452")),
    2:((".011019800","1.399415"),(".008948733","4.203312")),
    3:((".007768672","1.440987"),(".007521985","4.287627")),
    4:((".006529144","1.477042"),(".007001482","4.322766")),
    8:((".005528080","1.540771"),(".006656124","4.365672")),
    12:((".005466836","1.550341"),(".006645217","4.368333")),
    16:((".005462750","1.551374"),(".006644862","4.368463")),
}

# name, row coefficients, upper for L1 norm of the combined vertical kernel.
VERTICAL=(("row",(1,),"1"),("forward",(-1,1),".930358504"),
          ("center",(-Q(1,2),0,Q(1,2)),".786056584"))


def _exact(value):
    # Fraction(Rational) can preserve fixed-width integer parts. Normalize
    # before any arithmetic, including cross-products in comparisons.
    q=Q(value)
    return Q(index(q.numerator),index(q.denominator))


def violations(y,z,m=4,eps=0):
    """Yield all violated centered tests. Empty output never proves feasibility.

    Supply same-size grids of scalar int, Fraction, decimal string or float
    values and known nonnegative per-reading absolute error. A float input
    denotes the represented number, not a rounded decimal interval.
    """
    try:
        m=index(m)
    except TypeError as exc:
        raise ValueError("expected integer half-width") from exc
    if m not in TABLE:
        raise ValueError("uncertified half-width")
    n=len(y)
    eps=_exact(eps)
    if eps<0 or n==0 or n!=len(z):
        raise ValueError("wrong height or tolerance")
    w=len(y[0])
    if w<2*m+1 or any(len(row)!=w for grid in (y,z) for row in grid):
        raise ValueError("window too short or non-rectangular")
    def centers(grid):
        return [[(_exact(row[i+1])-_exact(row[i-1]))/2 for i in range(m,w-m)] for row in grid]
    a,b=centers(y),centers(z)
    for name,v,norm in VERTICAL:
        for s,(u,c) in zip((-1,1),TABLE[m]):
            limit=Q(u)*Q(norm)+Q(c)*eps*sum(map(abs,v))
            for j in range(n-len(v)+1):
                for i in range(w-2*m):
                    val=sum(vk*(a[j+k][i]+s*b[j+k][i]) for k,vk in enumerate(v))/2
                    if abs(val)>limit:
                        yield name,s,j,i+m,val,limit
