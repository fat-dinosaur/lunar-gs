"""Geometry-only checks. Neither statistic influences reconstruction."""
import numpy as np

from .bindings import METHODS, core


def summary(values):
    good = values[np.isfinite(values)]
    out = dict(n=int(good.size))
    if good.size:
        out.update(median=float(np.median(good)), p95=float(np.quantile(good, 0.95)),
                   maximum=float(good.max()))
    return out


def check_projection(views):
    """Check interpolated rows against direct SPICE roots at fixed probe points."""
    result = []
    for view in views:
        errors = []
        agreements = 0
        for e in (-96., 0., 96.):
            for s in (-96., 0., 96.):
                for height in (-11000., 0., 11000.):
                    ray = view.grid.radial(e, s)
                    measured = view.direct(e, s, height)
                    approx = view.project(ray, height, diagnostics=True)
                    masked = view.project(ray, height)
                    errors.append(np.linalg.norm(np.subtract(measured, approx)))
                    agreements += int(view.cam.inside(*measured) == bool(np.isfinite(masked).all()))
        report = summary(np.array(errors))
        report.update(total=len(errors), same_domain=agreements)
        result.append(report)
    return result


def motion_errors(views, maps):
    """Residual-to-chart first-order motion vs physical projection, native pixels."""
    if not maps:
        return {}
    e, s = core.grid()
    active = maps["common"]
    result = {}
    _, east_rate, south_rate = maps["plane_offset_es"]
    ref = maps["plane"][active]
    east, south = e[active], s[active]
    for method in METHODS[1:]:
        z = maps[method][active]
        stats = []
        for view, field in zip(views, maps["slopes"]):
            de, ds = (field[active]*(z-ref)[:, None]).T
            expected = view.project(view.grid.radial(east, south), z)
            displaced = view.project(view.grid.radial(east+de, south+ds),
                                     ref+de*east_rate+ds*south_rate)
            d = np.hypot(*np.subtract(expected, displaced))
            stats.append(summary(d))
        result[method] = stats
    return result
