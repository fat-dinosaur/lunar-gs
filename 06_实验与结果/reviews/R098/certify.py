"""R098 exact interval certificate. Python standard library, no floats or input."""
from math import isqrt

T = 10**16  # denominator for h, p, lambda, cos(theta) and sin^2(psi)
N = 64
QDEN = 10**8
LOW = 88817795
HIGH = 88817797


def nodes(lobatto):
    """Enclosures of sin^2(psi) for equally weighted cosine nodes."""
    cells = [(-T, -T), (T, T)] if lobatto else [(0, 0)]
    for _ in range(N.bit_length() - 1):
        new = []
        for lo, hi in cells:
            a = isqrt((T + lo) * T // 2)
            b = min(T, isqrt((T + hi) * T // 2) + 1)
            new.extend([(a, b), (-b, -a)])
        cells = new
    assert len(cells) == (2 if lobatto else 1) * N
    return [((T - hi) // 2, (T - lo + 1) // 2) for lo, hi in cells]


GAUSS = nodes(False)
LOBATTO = nodes(True)


def p_lower(h):
    return isqrt((T*h)**2 // (T*T-h*h))


def squared_bounds(s, L, p, P):
    """At sin^2(psi)=s/T, enclose (p'-lambda sqrt(p'^2+s/T))^2 times T^2."""
    lo = p - (L * (isqrt(p*p + T*s) + 1) + T-1) // T
    hi = P - L * isqrt(P*P + T*s) // T
    assert lo <= hi
    return (0 if lo <= 0 <= hi else min(lo*lo, hi*hi)), max(lo*lo, hi*hi)


def gauss_product(l, u, L):
    p, P = p_lower(l), p_lower(u)+1
    z = 1
    for _, s in GAUSS:
        z *= T*s + squared_bounds(s, L, p, P)[1]
    return z


def lobatto_product(h, L):
    assert 0 <= L < T
    p = p_lower(h)
    z = 1
    for s, _ in LOBATTO:
        z *= T*s + squared_bounds(s, L, p, p+1)[0]
    return z


def uniform_bound():
    # h <= 1/10 use lambda=0, h >= 3/5 use lambda=1.
    assert 9 * QDEN**2 > 11 * LOW**2
    assert 4 * QDEN**2 > 5 * LOW**2
    rhs = (T*QDEN)**(2*N)
    lhs = (2*LOW)**(2*N)
    todo = [(T//10, 3*T//5, 0)]
    accepted = depth = count = 0
    while todo:
        l, u, d = todo.pop()
        center = (l+u)//2
        L = min(T, 85112*T//10**6 + 205*center//100)
        assert 0 <= L <= T
        count += 1
        if gauss_product(l, u, L)*lhs < rhs:
            accepted += 1
            depth = max(depth, d)
        else:
            assert l < center < u and d < 45, (l, u, d, L)
            todo.extend([(l, center, d+1), (center, u, d+1)])
    assert count == 2*accepted-1
    print("lower", LOW, "/", QDEN, "verified leaves", accepted, "max depth", depth)


def integer_bracket(h, L):
    scale = 10**13
    # A product upper bound gives a lower bound on Q via Gauss averaging.
    # A product lower bound gives an upper bound on Q via Lobatto averaging.
    lo, hi = 0, scale
    g, a = gauss_product(h, h, L), (T*scale)**(2*N)
    while hi-lo > 1:
        m = (lo+hi)//2
        if (2*m)**(2*N)*g < a:
            lo = m
        else:
            hi = m
    low = lo
    lo, hi = 0, scale
    w, b = lobatto_product(h, L), (T*scale)**(4*N)
    assert (2*hi)**(4*N)*w > b
    while hi-lo > 1:
        m = (lo+hi)//2
        if (2*m)**(4*N)*w > b:
            hi = m
        else:
            lo = m
    assert low < hi
    return low, hi, scale


def example_bound():
    h = 318963*T//10**6
    L = 738986*T//10**6
    step = T//10**5
    a, c, b = [integer_bracket(h, x) for x in (L-step, L, L+step)]
    print("witness h", h, "/", T, "lambda", L, "/", T, "step", step, "/", T)
    print("point enclosures", a, c, b)
    assert max(a[1], b[1]) < c[0]
    # Convexity of 1/Q traps the minimum in this interval, and bounds it
    # below by 2/F_c - 1/F_e, where F_c >= Q(center), F_e <= Q(endpoints).
    F = c[1]
    E = min(a[0], b[0])
    assert (2*E-F)*c[2]*HIGH > F*E*QDEN
    print("upper", HIGH, "/", QDEN, "verified via convex reciprocal")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError('Enable Python assertions to check this certificate.')
    example_bound()
    uniform_bound()
