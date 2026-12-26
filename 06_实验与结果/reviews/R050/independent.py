"""R050 independent integer quadrature and scalar reference. No solver dependencies."""
from fractions import Fraction as Q
from math import factorial

D, H, S, L, CAP = 2048, 256, 2**30, 1024, 2**23
B, TAIL = Q(9, 32), Q(1, 2**56)
G, W, P = 2*D, 65536, 2**100
UNIT = Q(1, 2**68)
STEP_ERR = Q(1, 500_000_000)   # includes conversion margin when used in samples


def spatial(m):
    return Q(2*(m+9), S) + TAIL + B/(H*H)


def density(i):
    # Independent midpoint at t=(i+1/2)/W.  Approximate exp(-8 t^2 / (9 * 1024)).
    numerator = 2*(2*i+1)**2
    divisor = 9*W*W*1024
    x = P
    for j in range(12, 0, -1):
        x = P - numerator*x//(divisor*j)
    for _ in range(10):
        x = x*x//P
    return x


class Reference:
    def __init__(self):
        assert W % G == 0
        assert 1024*(Q(1, 16**13*factorial(13)) + Q(2, P)) + Q(1023, P) < UNIT
        assert Q(16*8, 24*W**2) + 32*UNIT + 2*TAIL + Q(1, 2**50) < STEP_ERR
        mass = moment = 0
        self.h = [0]
        self.th = [0]
        for i in range(8*W):
            v = density(i)
            mass += v
            moment += v*(2*i+1)
            if (i+1) % (W//G) == 0:
                self.h.append(mass)
                self.th.append(moment)
        self.total = 2*mass

    def prefix(self, t):
        """Integrals starting at zero, for integer multiples of 1/G, clipped at 8."""
        q = min(abs(t), 8*G)
        return (-self.h[q] if t < 0 else self.h[q]), self.th[q]

    def check(self, table):
        maximum = -1
        assert len(table) == 17*D+1 and int(table[0]) == int(table[-1]) == 0
        for k, value in enumerate(table, -17*D//2):
            a = self.prefix(2*k-G//2)[0]
            b = self.prefix(2*k+G//2)[0]
            diff = abs((b-a)*S - int(value)*self.total)
            if diff > maximum:
                maximum, worst = diff, k
        gap = Q(maximum, self.total*S)
        protection = 17*(Q(1, 12*W**2)+UNIT)+2*TAIL
        assert gap + protection < Q(1, S)
        return dict(nodes=len(table), first_max_k=worst, max_difference=float(gap),
                    exact_max_difference=str(gap), reference_guard=float(protection),
                    all_nodes_upper=float(gap+protection), limit=1/S)

    def step(self, g):
        """Normalized rising-step response, g/G from jump, two clipped moments."""
        a, _ = self.prefix(-8*G)
        b, c = self.prefix(g-G//2)
        d, e = self.prefix(g+G//2)
        # The ramp is 1 to the left, x+1/2-t in the middle, and 0 to the right.
        return (Q(b-a) + Q((g+G//2)*(d-b), G) - Q(e-c, 2*W))/self.total

    def samples(self, m, dg, jumps, noise=Q(0)):
        """0 outside on the far left. Alternating +1,-1 jumps. Truth dg/G."""
        assert all(isinstance(x, int) for x in jumps)
        assert jumps == sorted(set(jumps)) and abs(dg) <= G//2
        rows = []
        for shift in (0, dg):
            row = []
            for i in range(-m, m+1):
                value = sum((-1)**j * self.step(i*G + shift - a) for j, a in enumerate(jumps))
                assert 0 <= value <= 1
                value += noise if (i+len(rows)) % 2 else -noise
                binary = float(value)
                assert abs(Q(binary) - value) < Q(1, 2**50)
                row.append(binary)
            rows.append(row)
        # Outward slack relative to analytic bound, independent of float conversion of eps.
        eps = float(len(jumps)*STEP_ERR + noise + Q(1, 2**50))
        assert Q(eps) >= len(jumps)*STEP_ERR + noise
        return *rows, eps


def at_tick(table, c, tick):
    """Raw T by Python scalar addition, centered coords, no shifts or ndarray slicing."""
    n = len(c)//2
    m = n//2
    terms = [(((k % n)-m)*D + (tick if k >= n else 0), v) for k, v in enumerate(c) if v]
    result = 0
    end = (m+9)*H
    for s in range(-end, end+1):
        total = 0
        for x, v in terms:
            ix = 17*D//2 + s*(D//H) - x
            if 0 <= ix < len(table):
                total += v*int(table[ix])
        if abs(s) == end:
            assert total == 0
        result += max(0, total)
    return result


def rhs(c, t0, t1, w):
    n = len(c)//2
    a, b = sum(map(abs, c[:n])), sum(map(abs, c[n:]))
    endpoint = Q(max(t0, t1), S*H) + (a+b)*spatial(n//2)
    return endpoint, endpoint + B*a*b*Q(w*w, (a+b)*D*D)


def hull(segments):
    """Mark interiors of elementary cells, retaining gaps even when no ticks survive."""
    taken = bytearray(2*L)
    for i, j in segments:
        taken[L+i:L+j] = bytes([1])*(j-i)
    i, j = taken.find(0), taken.rfind(0)
    if i < 0:
        return "conflict", [-.5, .5]
    bounds = [(i-L)/D, (j+1-L)/D]
    return ("unknown" if bounds == [-.5, .5] else "bounded"), bounds
