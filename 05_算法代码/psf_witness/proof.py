"""Integer/Fraction checker for Bernstein radiance families. No optimizer imports."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial
from numbers import Real, Integral

D = 1 << 24            # displacement ticks
X = 2*D                # centre and radius ticks
S = 1 << 52            # primitive values
U = 1 << 42            # radiance = 1/2 + integer/(2U)
Q = 4
LIMIT = 64
VERSION = "E018.inner.1"
BITS = 192
BASE = 1 << BITS
DENSITIES = (4, 8, 16)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def scalar(x):
    require(isinstance(x, Real) and not isinstance(x, bool), "real scalar required")
    if isinstance(x, Integral):
        return F(int(x))
    try:
        return F(*x.as_integer_ratio())
    except (ValueError, OverflowError, AttributeError) as exc:
        raise ValueError("non-finite scalar") from exc


def inputs(y, z, eps):
    try:
        a, b = tuple(map(scalar, y)), tuple(map(scalar, z))
    except TypeError as exc:
        raise ValueError("expected sequences") from exc
    e = scalar(eps)
    require(1 <= len(a) == len(b) <= 17 and len(a) % 2 and e >= 0, "bad sizes or noise")
    return a, b, e


def _gauss(k):
    """Approximate exp(-8x^2/9) and its primitive from 0. Units BASE."""
    num, den = -8*k*k, 9*X*X
    term = area = density = BASE
    for j in range(1, 257):
        term = term*num//(j*den)
        density += term
        area += term//(2*j+1)
        if term in (0, -1) and j >= 64:
            # At -1 the next non-negative term is 0, at 0 all terms are 0.
            break
    return density, k*area//X


C = 2*_gauss(8*X)[1]


@lru_cache(maxsize=8192)
def primitive(k):
    """Integer H, H', ..., H'''' at x=k/X. Error per entry < 1/S."""
    if abs(k) >= 8*X:
        return (k*(S//X), S, 0, 0, 0) if k > 0 else (0,)*5
    density, integral = _gauss(k)
    cdf = C//2+integral
    # H=x*Phi + sigma^2 * normalized density.
    def rounded(num, den):
        return (num*S+den//2)//den
    return (rounded(16*k*cdf+9*X*density, 16*X*C), rounded(cdf, C),
            rounded(density, C), rounded(-16*k*density, 9*X*C),
            rounded((256*k*k-144*X*X)*density, 81*X*X*C))


@lru_cache(maxsize=64)
def weights(p):
    """Signed Bernstein product and degree elevation, without row denominator."""
    rows = []
    for j in range(p+Q+1):
        terms = []
        for i in range(p+1):
            for k in range(Q+1):
                v = sum((-1)**(k-l)*comb(k, l)*comb(Q-k, j-i-l)
                        for l in range(k+1) if 0 <= j-i-l <= Q-k)
                if v:
                    terms.append((i, k, v*comb(p, i)))
        rows.append(tuple(terms))
    return tuple(rows)


def _moments(m, density, centre, controls, order):
    """Pixel by polynomial control by derivative. All products use Python integers."""
    bins = 2*(m+4)*density
    stride = X//density
    # At row -m, centre minus the RIGHT edge of the farthest bin
    # minus 1/2 is -(2m+4.5)+centre/X. Other rows shift by one.
    origin = centre-(2*m+4)*X-X//2
    length = bins+2*m*density+density+1
    nodes = [primitive(origin+k*stride) for k in range(length)]
    per_row = [[[] for _ in controls] for _ in range(2*m+1)]
    for j in range(order+1):
        table = [value[j] for value in nodes]
        boxes = [u-v for u, v in zip(table[density:], table)]
        cells = [u-v for u, v in zip(boxes[1:], boxes)]
        # Increasing the bin coordinate decreases the kernel argument.
        cells.reverse()
        for r, row in enumerate(per_row):
            start = (2*m-r)*density
            c = cells[start:start+bins]
            for h, b in enumerate(controls):
                row[h].append(sum(a*x for a, x in zip(b, c, strict=True)))
    return per_row


def check_piece(a, b, eps, piece):
    """Return one certified closed tick interval and its error bound, or reject."""
    require(type(piece) is dict, "piece required")
    left, right, density = (piece.get(k) for k in ("left", "right", "density"))
    require(type(left) is type(right) is int and -D//2 <= left < right <= D//2,
            "bad endpoints")
    require(type(density) is int and density in DENSITIES, "bad cell density")
    controls = piece.get("controls")
    m = len(a)//2
    bins = 2*(m+4)*density
    require(type(controls) is list and 1 <= len(controls) <= 5 and len(controls)*bins <= 2048
            and all(type(row) is list and len(row) == bins
                    and all(type(x) is int and abs(x) <= U for x in row) for row in controls),
            "bad radiance controls")
    p, width = len(controls)-1, right-left
    denom = 2*U*S
    half = F(1, 2)
    err = F(0)
    for obs, row in zip(a, _moments(m, density, 0, controls, 0), strict=True):
        err = max(err, max(abs(F(entry[0], denom)+half-obs) for entry in row))
    if "right_inverse" not in piece:
        require(err+F(2*bins, S) <= eps, "first frame")
    base = denom*X**Q*factorial(Q)
    factors = [width**k * X**(Q-k) * (factorial(Q)//factorial(k)) for k in range(Q+1)]
    second = F(0)
    for obs, row in zip(b, _moments(m, density, left+right, controls, Q), strict=True):
        for j, terms in enumerate(weights(p)):
            value = sum(row[i][k]*v*factors[k] for i, k, v in terms)
            second = max(second, abs(F(value, base*comb(p+Q, j))+half-obs))
    # Spatial weight errors and Taylor remainder, valid on the full interval.
    upper = max(err+F(2*bins, S), second+F(4*bins, S)+F(width, X)**5/4)
    if "right_inverse" in piece:
        from .correction import bounds
        bounds(m, piece, upper)
        return left, right, F(0)
    require(upper <= eps, "second frame or Taylor error")
    return left, right, upper


def merge(segments):
    out = []
    for a, b in sorted(segments):
        if out and a <= out[-1][1]:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return [[a/D, b/D] for a, b in out]


def verify(y, z, eps, certificate):
    """Independently recheck every piece. Never fills gaps between pieces."""
    a, b, e = inputs(y, z, eps)
    require(type(certificate) is dict and certificate.get("version") == VERSION,
            "bad certificate version")
    if certificate.get("constant") is not None:
        value = certificate["constant"]
        require(type(value) is list and len(value) == 2 and all(type(x) is int for x in value)
                and 0 <= value[0] <= value[1] and value[1] > 0
                and certificate.get("pieces") == [], "bad constant")
        require(max(abs(x-F(*value)) for x in a+b) <= e, "constant outside noise box")
        result = [[-.5, .5]]
    else:
        pieces = certificate.get("pieces")
        require(type(pieces) is list and len(pieces) <= LIMIT, "invalid piece count")
        result = merge(check_piece(a, b, e, piece)[:2] for piece in pieces)
    require(certificate.get("intervals") == result, "incorrect union")
    return [tuple(pair) for pair in result]
