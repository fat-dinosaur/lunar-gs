"""PT01 independent exact moment computations. No symbolic package needed."""
from fractions import Fraction as Q
from math import factorial, prod

# Polynomial in (sigma, dt, U, V, R, S). The last four are independent.
# U,V ~ N(0,1), R,S ~ uniform[-1,1]. Only the jet of interest is retained.
ZERO = (0, 0, 0, 0, 0, 0)
ORDER = 6
T0 = Q(1, 4)
Q0 = (Q(1, 4), Q(-1, 4))
A = (1, Q(1, 2))
# gamma * J ell is the image shift coefficient, D**p the relative mass.
VARIANTS = {
    "raw": (0, 0),
    "projected_mean": (1, 0),
    "center": (4, 0),
    "equal_ground_mean": (1, 3),
    "weight": (0, 4),
}


def normal(n):
    return Q(0 if n % 2 else prod(range(1, n, 2)))


def uniform(n):
    return Q(0 if n % 2 else 1, n+1)


class Poly:
    def __init__(self, terms):
        self.terms = {key: Q(v) for key, v in terms.items() if v}

    @staticmethod
    def get(obj):
        if isinstance(obj, Poly):
            return obj
        return Poly({ZERO: obj})

    def __add__(self, other):
        out = self.terms.copy()
        for key, v in self.get(other).terms.items():
            out[key] = out.get(key, 0)+v
        return Poly(out)

    __radd__ = __add__

    def __neg__(self):
        return Poly({key: -a for key, a in self.terms.items()})

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return other+(-self)

    def __mul__(self, other):
        values = self.get(other).terms
        out = {}
        for i, a in self.terms.items():
            for j, b in values.items():
                if i[0]+j[0] <= ORDER and i[1]+j[1] <= 1:
                    key = tuple(x+y for x, y in zip(i, j))
                    out[key] = out.get(key, 0)+a*b
        return Poly(out)

    __rmul__ = __mul__

    def __pow__(self, k):
        if k < 0:
            raise ValueError("use reciprocal explicitly")
        out = self.get(1)
        for _ in range(k):
            out = out*self
        return out

    def reciprocal(self):
        a = self.terms[ZERO]
        u = 1-self*(1/a)
        return sum((u**i for i in range(ORDER+2)), self.get(0))*(1/a)

    def expectation(self):
        out = {}
        for (i, j, u, v, r, s), a in self.terms.items():
            key = (i, j, 0, 0, 0, 0)
            out[key] = out.get(key, 0)+a*normal(u)*normal(v)*uniform(r)*uniform(s)
        return Poly(out)

    def pair(self, degree):
        return tuple(self.terms.get((degree, j, 0, 0, 0, 0), Q()) for j in (0, 1))


sigma, dt, U, V, R, S = [Poly({tuple(int(i == j) for j in range(6)): 1}) for i in range(6)]
t = T0+dt


def equal(a, b):
    if (a-b).terms:
        raise ArithmeticError("rational coefficient mismatch")


def shear():
    """Exact polynomial integral through degree six, including a finite pixel."""
    out = {}
    for name, x, y in (("point", Poly.get(Q0[0]), Poly.get(Q0[1])),
                       ("pixel", Q0[0]+R*Q(1, 8), Q0[1]+S*Q(1, 10)),
                       ("origin", Poly.get(0), Poly.get(0))):
        # Verify by solving the inverse of the actual tangent maps.
        x2 = y-t*x*x*Q(1, 2)
        physical = x2+sigma*V
        a = x+sigma*U
        for move in (0, 1):
            b = y+sigma*V-t*a*a*Q(1, 2)-t*a*(x-a)-move*t*sigma**2*Q(1, 2)
            linear = (b-physical).expectation()
            quadratic = (b*b-physical*physical).expectation()
            equal(linear, (1-move)*t*sigma**2*Q(1, 2))
            expected = ((1-move)*t*x2*sigma**2+t*t*sigma**4*Q(3-move, 4)).expectation()
            equal(quadratic, expected)
            if name == "origin" and move:
                cubic = ((a+b)**3-(a+physical)**3).expectation()
                equal(cubic, 3*t*sigma**4+t**3*sigma**6)
                out["cubic_center"] = serialize(cubic)
            out[name+("_center" if move else "_raw")] = serialize(quadratic)
    # At t0 cancel the value but freeze the image shift for differentiation.
    frozen = (y+sigma*V-t*a*a*Q(1, 2)-t*a*(x-a)-T0*sigma**2*Q(1, 2)-physical).expectation()
    equal(frozen, (t-T0)*sigma**2*Q(1, 2))
    out["linear_frozen_shift"] = serialize(frozen)
    return out


def serialize(poly):
    return {str(i): [str(x) for x in poly.pair(i)] for i in (2, 4, 6)}


def material(x, y):
    return Q(1, 2)+(x-y+x*y)*Q(1, 8)


def pinhole():
    """Independent series of the exact normalized kernel, including scalar mass."""
    aq = sum(a*b for a, b in zip(A, Q0))
    g = 1+t*aq
    x, y = (z*g.reciprocal() for z in Q0)
    ex, ey = (t*g*a for a in A)
    rho = 1-sigma*(ex*U+ey*V)
    inv = rho.reciprocal()
    target = material(x, y)
    color = material(x+sigma*U, y+sigma*V)
    equal(color.expectation(), target)
    results = {}
    for name, (gamma, p) in VARIANTS.items():
        f = rho*U+sigma*gamma*ex*inv
        h = rho*V+sigma*gamma*ey*inv
        log_ratio = (U*U+V*V-f*f-h*h)*Q(1, 2)
        # Every term contains sigma. Higher powers cannot affect the requested jet.
        if any(i[0] == 0 for i in log_ratio.terms):
            raise ArithmeticError("unexpected constant exponent")
        correction = Poly.get(1)
        term = Poly.get(1)
        for i in range(1, ORDER+1):
            term = term*log_ratio
            correction += term*Q(1, factorial(i))
        weight = rho**p*correction
        if name == "center":
            # Extra check for accumulation before division, see DERIVATION section 4.
            scale = 6*(ex**2+ey**2)
            if weight.expectation().pair(2) != (-scale).pair(0):
                raise ArithmeticError("pixel mass coefficient mismatch")
            balanced = weight*(1+sigma**2*scale*inv**2)
            if (balanced.expectation().pair(2) != (0, 0)
                    or (balanced*color).expectation().pair(2) != (0, 0)):
                raise ArithmeticError("pixel mass compensation failed")
        delta = (weight*(color-target)).expectation()*weight.expectation().reciprocal()
        if any(i[0] not in (2, 4, 6) for i in delta.terms):
            raise ArithmeticError("parity or zero-order error")
        predicted = (4-p-gamma)*(ex*(1+y)+ey*(x-1))*Q(1, 8)
        if delta.pair(2) != predicted.pair(0):
            raise ArithmeticError("theorem disagrees with exact moments")
        results[name] = serialize(delta)
    return results
