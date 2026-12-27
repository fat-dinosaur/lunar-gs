"""Small exact-rational checks on frozen, already scaled observations.

Inputs are exact integers, fractions, decimal strings or represented floats.
No tolerances, implicit priors, missing-row removal, image or camera IO.
See README for the model, units, compatibility and finite-step obligations.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt


def _rat(x):
    if isinstance(x, bool):
        raise ValueError("boolean coefficient")
    return F(x)


def _vec(xs, size=None):
    if isinstance(xs, (bytes, str)):
        raise ValueError("expected a vector")
    v = tuple(map(_rat, xs))
    if not v or (size is not None and len(v) != size):
        raise ValueError("empty or wrong dimension")
    return v


def _nn(x):
    z = _rat(x)
    if z < 0:
        raise ValueError("negative budget")
    return z


def _dot(u, v):
    return sum((a*b for a, b in zip(u, v, strict=True)), F(0))


def _axpy(u, c, v):
    return tuple(a+c*b for a, b in zip(u, v, strict=True))


def _target(step, metric):
    """Return L^T L step with metric=L, identity by default."""
    if metric is None:
        return step
    rows = tuple(_vec(row, len(step)) for row in metric)
    if not rows:
        raise ValueError("empty metric")
    r = tuple(_dot(row, step) for row in rows)
    return tuple(_dot(col, r) for col in zip(*rows, strict=True))


def _root_upper(x, bits=64):
    if not isinstance(bits, int) or bits < 0:
        raise ValueError("bits")
    # Dyadic ceiling, used only for the displayed lower bound, never to vote.
    n = isqrt((x.numerator << (2*bits)) // x.denominator)
    v = F(n, 1 << bits)
    return v if v*v == x else F(n+1, 1 << bits)


def score(y, d):
    """T after the same frozen transform on observation and prediction."""
    d = _vec(d)
    return 2*_dot(d, _vec(y, len(d))) - _dot(d, d)


def box_charge(weight, modes, radii):
    """Support of additive modes (one observation vector per coefficient).

    A None radius denotes an unbounded coefficient. Return None for +infinity.
    Use one column per common error across all rows, including controls.
    """
    w = _vec(weight)
    terms = [(_dot(w, _vec(m, len(w))), None if r is None else _nn(r))
             for m, r in zip(modes, radii, strict=True)]
    if any(c and r is None for c, r in terms):
        return None
    return sum((abs(c)*r for c, r in terms if r is not None), F(0))


@dataclass(frozen=True)
class Direction:
    state: str
    T: F
    gain: F | None = None
    margin: F | None = None
    leakage2: F | None = None
    variation2: F | None = None

    def lower(self, bits=64):
        """Outward bound for a successful guard, or None. Increase bits if tiny."""
        if self.state != "conditional_improvement":
            return None
        a = self.margin - _root_upper(self.leakage2, bits)
        b = self.gain + _root_upper(self.variation2, bits)
        return 2*max(F(0), a)/b


def direction(y, d, step, pullback, *, midpoint, charge, orthogonal2,
              curvature, normal2, metric=None):
    """Conditional one-sided test. Requires a compatible physical model.

    All transforms, charges and bounds external. No compatibility claim.

    phi(x)=d.T @ f(x), midpoint=phi(step/2), pullback=grad phi(step/2).
    curvature bounds the operator norm of Hessian phi on the full tube.
    orthogonal2 and normal2 bound squared distances from step/2 in the
    tangent and normal directions of the true equal-loss hyperplane.
    A missing bound is None, not zero. See README for exact affine use.
    """
    d, u = _vec(d), _vec(step)
    y, p = _vec(y, len(d)), _vec(pullback, len(u))
    a, T = _target(u, metric), score(y, d)
    aa = _dot(a, a)
    if aa == 0:
        return Direction("unchanged", T)
    if charge is None or curvature is None or midpoint is None:
        return Direction("missing_bound", T)
    K = _nn(curvature)
    beta = _dot(a, p)/aa
    perp2 = _dot(p, p) - beta*beta*aa
    if (orthogonal2 is None and (perp2 or K)) or (normal2 is None and K):
        return Direction("missing_bound", T)
    R2 = _nn(orthogonal2) if orthogonal2 is not None else F(0)
    H2 = _nn(normal2) if normal2 is not None else F(0)
    margin = _dot(d, y) - _rat(midpoint) - _nn(charge) - K*R2/2
    leakage2 = R2*perp2
    variation2 = K*K*(R2+H2)/aa
    if beta <= 0 or beta*beta < variation2:
        state = "slope_not_certified"
    elif margin <= 0 or margin*margin <= leakage2:
        state = "not_certified"
    else:
        state = "conditional_improvement"
    return Direction(state, T, beta, margin, leakage2, variation2)


@dataclass(frozen=True)
class Interval:
    """Exact range center +/- sqrt(radius2) for a compatible visible target."""
    state: str
    residual2: F
    fail2: F
    center: F | None = None
    radius2: F | None = None
    weight: tuple | None = None

    def lower(self, bits=64):
        if self.center is None or self.radius2 is None:
            return None
        return self.center - _root_upper(self.radius2, bits)


def full(y, jac, step, *, noise2, nuisance=None, metric=None):
    """Sharp range of true squared-error reduction in an affine Euclidean ball.

    y = jac @ x + nuisance @ theta + e, ||e||^2 <= noise2.
    Both matrices are row-major. theta and x are unrestricted. metric is
    the factor L of the physical loss ||L(x-step)||^2. noise2=None reports
    the minimum squared residuals only, with no geometric verdict.
    """
    y, u = _vec(y), _vec(step)
    A = tuple(_vec(row, len(u)) for row in jac)
    if len(A) != len(y):
        raise ValueError("row count")
    a = _target(u, metric)
    rhs = a
    if nuisance is not None:
        H = tuple(_vec(row) for row in nuisance)
        if len(H) != len(y) or len({len(h) for h in H}) != 1:
            raise ValueError("nuisance shape")
        A = tuple(r+h for r, h in zip(A, H, strict=True))
        rhs += (F(0),)*len(H[0])
    budget = None if noise2 is None else _nn(noise2)
    # Orthogonalize the constraints col_i . w = rhs_i without square roots.
    basis = []
    visible = True
    for v, t in zip(zip(*A, strict=True), rhs, strict=True):
        for b, s, b2 in basis:
            c = _dot(v, b)/b2
            v, t = _axpy(v, -c, b), t-c*s
        v2 = _dot(v, v)
        if v2:
            basis.append((v, t, v2))
        elif t:
            visible = False
    residual, w = y, (F(0),)*len(y)
    for b, s, b2 in basis:
        residual = _axpy(residual, -_dot(y, b)/b2, b)
        w = _axpy(w, s/b2, b)
    r2 = _dot(residual, residual)
    center = 2*_dot(w, y)-_dot(a, u) if visible else None
    # Distance to the set of observations compatible with nonimprovement.
    fail2 = r2
    if visible and center > 0:
        fail2 += center*center/(4*_dot(w, w))
    if budget is not None and r2 > budget:
        return Interval("incompatible", r2, fail2)
    if not visible:
        return Interval("unobservable", r2, fail2)
    if budget is None:
        return Interval("budget_unknown", r2, fail2, center, weight=w)
    radius2 = 4*(budget-r2)*_dot(w, w)
    if center*center > radius2:
        state = "improved" if center > 0 else "worse"
    elif not center and not radius2:
        state = "unchanged"
    else:
        state = "not_certified"
    return Interval(state, r2, fail2, center, radius2, w)


def witness(y, jac, step, weight, *, modes, radii, metric=None):
    """A conditional lower bound with bounded or free disturbance modes.

    Mode columns include every error source, control rows included.
    Returns None for an invalid witness or an unbounded exposure.
    This does not check data compatibility or optimize the witness.
    """
    y, u = _vec(y), _vec(step)
    w = _vec(weight, len(y))
    A = tuple(_vec(row, len(u)) for row in jac)
    if len(A) != len(y):
        raise ValueError("row count")
    a = _target(u, metric)
    pulled = tuple(_dot(w, col) for col in zip(*A, strict=True))
    charge = box_charge(w, modes, radii)
    if pulled != a or charge is None:
        return None
    return 2*(_dot(w, y)-charge)-_dot(a, u)
