"""Synthetic R390 verification. No captures or detector files."""
from fractions import Fraction as F
from math import exp, floor, log, sqrt
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from profile80 import lift, neglog2, regions, transform, interior
import numpy as np
from scipy.spatial.transform import Rotation
import field


def peak(eye, s, y, d, block, depth=5):
    # Direct quadratic restricted to the ray in (L,R,V). Var(V)=4, independent.
    a, k, b = block
    det = a*b-k*k
    x, r = s-d/2, s+d/2
    t = (x, r)[eye]
    c0 = t*t*(a+b-2*k)/det
    c1 = t*((b-k)*x+(a-k)*r)/det
    c2 = (b*x*x-2*k*x*r+a*r*r)/det+y*y/F(4)
    z = depth*(1-c1/c2)
    assert 1 < z < 10
    return c0-c1*c1/c2


def quant(g, bits):
    N = 2**bits-1
    q = floor(N*exp(-float(g)/2)+.5)
    lo, hi = F(max(0, 2*q-1), 2*N), F(min(2*N, 2*q+1), 2*N)
    # exp is only a proposal. Both sides of the code bin are certified.
    assert (hi == 1 and g == 0) or neglog2(hi)[1] < g
    assert lo == 0 or g < neglog2(lo)[0]
    return q, lo, hi


def row_data(d, block, bits, span=(1, 2, 3)):
    out = []
    for eye, t in product((0, 1), [i*j for i in span for j in (-1, 1)]):
        s = (d/2, -d/2)[eye]+t
        g = peak(eye, s, 0, d, block)
        _, l, u = quant(g, bits)
        out.append((eye, s, l, u))
    return out


def solve(rows, d, dx=0, err=0, parts=1, vertical=0):
    # Two independent horizontal centre intervals and a single shared brightness offset.
    def divide(c, h):
        if not h:
            return [(c, c)]
        return [(c-h+2*h*i/parts, c-h+2*h*(i+1)/parts) for i in range(parts)]

    lbox, rbox, obox = divide(d/2, dx), divide(-d/2, dx), divide(0, err)
    bands = []
    cleared = True
    for offset in obox:
        obs = transform(rows, offset)
        if vertical:
            # fy=1000, z_far=10, sigma_min >= 0.005 m. sqrt(g) Lipschitz.
            eta = vertical*2
            obs = [(e, s, lo-b, hi+b) for e, s, lo, hi in obs
                   for b in (4*eta+eta**2,) if hi <= 4 and lo > b]
        for l, r in product(lbox, rbox):
            cleared &= interior(obs, l, r, d*5, 1, 10)
            bands.extend(regions(obs, l, r, d*5, 1, 10))
    if not cleared:
        print("clip unresolved", dx, err, parts, vertical)
    if not bands:
        return None
    return min(seg.low for seg in bands), max(seg.high for seg in bands)


def rho(x):
    return (1 if x >= 0 else -1)*sqrt(float(abs(x)))


def check_block(block, d, gobs):
    a, k, b = block
    assert a*b > k*k
    for eye, s, lo, hi in gobs:
        g = peak(eye, s, 0, d, block)
        assert lo <= g <= hi


def naive(rows, d):
    # Four rays ±2. Compute A, Ar and K by independent intervals, losing dependency.
    gobs = transform(rows)
    assert len(gobs) == 4
    vals = []
    for e, s, l, u in gobs:
        vals.append((4/u, 4/l))
    rhs = []
    for lm, lp, rm, rp in product(*vals):
        f, h = (lp-lm)/8, (rp-rm)/8
        D = (f-h)/d
        a, b = (lm+lp)/2-4*D, (rm+rp)/2-4*D
        rhs.append((a, b, a-d*f))
    low, high = [list(map(fn, zip(*rhs))) for fn in (min, max)]
    if min(low[:2]) <= 0:
        return -1., 1.
    corners = [float(k)/sqrt(float(a*b)) for a, b, k in product(*zip(low, high))]
    return max(-1., min(corners)), min(1., max(corners))


def direct(rows, d, *, block=False):
    A, b = [], []
    for e, s, l, u in rows:
        i = float((l+u)/2)
        q = float((s+d/2)/d)
        t = float(s-(-1)**e*d/2)
        A.append([q*q, 2*q*(1-q), (1-q)**2])
        b.append(t*t/(-2*log(i)))
    a, k, b = np.linalg.lstsq(A, b, rcond=None)[0]
    if block:
        return tuple(F(float(x)) for x in (a, k, b))
    return k/sqrt(a*b) if min(a, b)>0 else float("nan")


def main_table():
    true = (4, 2, 4)
    witness = None
    print("d bits naive4 low/high joint4 low/high joint12 low/high fit12")
    for d, bits in product(map(F, (10, 40, 200)), (8, 10, 12, 16)):
        rows = row_data(d, true, bits)
        small = row_data(d, true, bits, (2,))
        both = []
        for obs in (small, rows):
            intervals = transform(obs)
            if not interior(intervals, d/2, -d/2, 5*d, 1, 10):
                print("clip unresolved", d, bits, len(obs))
            got = regions(intervals, d/2, -d/2, 5*d, 1, 10)
            lo, hi = min(x.low for x in got), max(x.high for x in got)
            assert lo <= F(1, 4) <= hi
            both.append((lo, hi))
            for segment in got:
                for x in (segment.block, segment.low_block, segment.high_block):
                    if x is not None:
                        check_block(x, d, intervals)
            inner = regions(transform(obs, inner=True), d/2, -d/2, 5*d, 1, 10)
            for s in inner:
                for x in (s.block, s.low_block, s.high_block):
                    if x is not None:
                        check_block(x, d, transform(obs, inner=True))
            assert min(x.low for x in inner) >= lo and max(x.high for x in inner) <= hi
            if obs == rows and d == 40 and bits == 12:
                witness = inner[0].block
        assert both[0][0] <= both[1][0] <= both[1][1] <= both[0][1]
        print(d, bits, *(f"{v:.8f}" for v in (*naive(small, d), *map(rho, both[0]),
                                              *map(rho, both[1]), direct(rows, d))))
    return witness


def collisions():
    for d in map(F, (40, 200, 400)):
        for j in range(1, 21):
            k = F(4, 2**j)
            n = 0
            for e, t, y in product((0, 1), range(-6, 7), range(-6, 7)):
                s = (-1)**e*d/2+t
                q1, q2 = (quant(peak(e, s, y, d, (4, b, 4)), 8)[0] for b in (-k, k))
                n += q1 != q2
            print("opposite", d, j, "different codes", n, "/338")
            if not n:
                assert row_data(d, (4, k, 4), 8) == row_data(d, (4, -k, 4), 8)
                break
        else:
            raise AssertionError("no tested collision")


def calibration():
    d = F(40)
    rows = row_data(d, (4, 2, 4), 12)
    for radius in (F(1, 1000), F(1, 100), F(1, 20)):
        for subs in (1, 4):
            limits = solve(rows, d, dx=radius, parts=subs)
            assert limits[0] <= F(1, 4) <= limits[1]
            print("horizontal", float(radius), subs, *map(rho, limits))
        limits = solve(rows, d, vertical=radius)
        assert limits[0] <= F(1, 4) <= limits[1]
        print("vertical", float(radius), *map(rho, limits))
    for bias in (F(1, 1000), F(1, 200)):
        for subs in (1, 8):
            limits = solve(rows, d, err=bias, parts=subs)
            assert limits[0] <= F(1, 4) <= limits[1]
            print("common", float(bias), subs, *map(rho, limits))


def writeback(block):
    X, S = lift(block, 20, -20, 1000, 1000, F(1, 5), vertical=4)
    eig, R = np.linalg.eigh(np.asarray(S, float))
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    state = dict(xyz=np.array([X], float), quat=Rotation.from_matrix(R).as_quat()[None, [3,0,1,2]],
                 scale=np.sqrt(eig)[None], alpha=np.array([.6]), gray=np.array([.7]),
                 id=np.array([1]), parent=np.array([-1]), born=np.array([0]))
    assert field.validate(state) == 1
    reconstructed = field.covariance(state['quat'], state['scale'])[0]
    prec = np.linalg.inv(reconstructed)
    delta = np.linalg.norm(reconstructed-np.array(S, float))/np.linalg.norm(reconstructed)
    print("block", *map(float, block), "axes m", *np.sqrt(eig), "reconstruction error", delta)
    assert delta < 1e-10
    margin = 1.
    for e, s, l, u in row_data(F(40), (4, 2, 4), 12):
        m = state['xyz'][0]-np.array([.2*e,0,0])
        v = np.array([float(s)/1000, 0, 1])
        z = (m@prec@v)/(v@prec@v)
        q = m-z*v
        I = exp(-.5*(q@prec@q))
        margin = min(margin, I-float(l), float(u)-I)
        assert 1 < z < 10 and margin > 0
    print("12 rays passed, min float margin", margin)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    writeback(main_table())
    collisions()
    calibration()
    print("OK")
