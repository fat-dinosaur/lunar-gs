"""PP01 scalar proposals from two short observations. Units are grid spacings."""

METHODS = ("direct", "lagrange6", "spline", "gs_box", "bspline_box",
           "gs_fit", "bspline_fit", "gs_mass")

__all__ = ["METHODS", "predict", "diagnose"]


def predict(y, z, eps):
    """Return {method: float} for y(i)=A(i), z(i)=A(i+d). Neutral is zero."""
    from ._solve import solve
    return solve(y, z, eps, diagnostics=False)


def diagnose(y, z, eps):
    """Same calculation, returning scores and status as well as proposals."""
    from ._solve import solve
    return solve(y, z, eps, diagnostics=True)
