"""Exact continuous 1-D constructions. No image or terrain IO."""
from dataclasses import dataclass
from fractions import Fraction as F

N, Q, C, Y = 33, 4096, 16, 16
I = range(N)
ZERO = (F(0),)*N
HALF = F(1,2)
DENSE = tuple(range(4,29))
SPARSE = (8,16,24)


@dataclass(frozen=True)
class World:
    name: str
    truth: tuple
    d: tuple = (0,0)
    edge_offset: tuple = (0,0)
    hidden: int | None = None

    @property
    def slope(self):
        return max(abs(a-b) for a,b in zip(self.truth,self.truth[1:]))

    def limits(self):
        return (self.slope, max(map(abs,self.d)), max(map(abs,self.edge_offset)))


def catalogue(c=C):
    plane = (F(1),)*N
    yield World("plane",plane)
    yield World("tent",tuple(max(F(0),1-F(abs(i-c),4)) for i in I))
    for spot in (c-1,c+1):
        for s,kind in ((-1,"pit"),(1,"hill")):
            yield World(f"{kind}_{spot}",tuple(1+F(s*(i==spot),4) for i in I),hidden=spot)
    yield World("radiance",ZERO,edge_offset=(-HALF,HALF))
    yield World("camera",ZERO,d=(-HALF,HALF))
    yield World("notch",tuple(F(int(i!=c-1)) for i in I),hidden=c-1)


def signature(c=C):
    # Nominal input as a function of observed edge position only.
    def row(first):
        return tuple(0 if i<first-1 else 512 if i==first-1 else
                     3584 if i==first else Q for i in I)
    return row(c),row(c+1)


def expose(w, c=C, common=False):
    """Integrate the projected intervals on the bright and dark sides separately."""
    def h(x):
        if x<=0 or x>=32:
            return w.truth[0 if x<=0 else -1]
        k = int(x)
        return w.truth[k]+(x-k)*(w.truth[k+1]-w.truth[k])
    views,clean = [],[]
    for v,s in enumerate((-HALF,HALF)):
        edge = c+(0 if common else w.edge_offset[v])
        knots = sorted(set([*range(-8,41),edge]))
        uv = [x+s*h(x)+w.d[v] for x in knots]
        mass,cover = [F(0)]*35,[F(0)]*35
        for x,l,u in zip(knots,uv,uv[1:]):
            assert l<u, "fold"
            for j in range(max(-1,int(l//1)-1),min(34,int(u//1)+2)):
                length = max(0,min(u,j+HALF)-max(l,j-HALF))
                cover[j+1] += length
                if x>=edge:
                    mass[j+1] += Q*length
        assert all(t==1 for t in cover)
        read = tuple((a+6*b+d)/8 for a,b,d in zip(mass,mass[1:],mass[2:]))
        code = tuple(int((r+HALF)//1) for r in read)
        assert all(0<=k<=Q and abs(r-k)<=HALF for k,r in zip(code,read))
        views.append(code)
        clean.append(tuple(mass))
    return tuple(views),tuple(clean)


def truth_check(w,c=C):
    code,image = expose(w,c)
    _,shared = expose(w,c,common=True)
    assert code==signature(c), w.name
    difference = max(abs(a-b) for va,vb in zip(image,shared) for a,b in zip(va,vb))
    delta = max(map(abs,w.d))
    assert difference==Q*max(map(abs,w.edge_offset))
    assert max(map(abs,w.truth))<=4
    return w.slope, delta, difference, shared


def nominal_positive_bound():
    # A 4-box deficit, B 4-box excess. Their overlap cannot exceed e.
    a = F(4*(512+4),3*Q)
    e = (1+F(9,7))*a
    d = F(1,16)
    lower = 1-2*d-F(9,8)*e
    assert e<4*F(7,9) and e<(1+F(7,9))*(F(7,2)-2-d)
    assert lower>0
    return a,e,lower


def depth(h,j):
    return (h[j-4]+h[j+4])/F(2)-h[j]


def mean_abs(x,t):
    return sum(abs(a-b) for a,b in zip(x,t,strict=True))/N
