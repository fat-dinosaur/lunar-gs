"""Real-arithmetic envelopes for the registered regular 9x9 layout. Not interval floating point."""
import numpy as np

from .fixtures import axis, grid, views


def _axis_bounds(x, d, kernel):
    a = axis - x[:, None]
    near, far = np.maximum(np.abs(a) - d, 0), np.abs(a) + d
    if kernel == "gaussian":
        # Gaussian separability and normalized exponential derivative.
        low, high = np.exp(-1.5*far**2), np.exp(-1.5*near**2)
        lo = low/high.sum(axis=1, keepdims=True)
        hi = high/low.sum(axis=1, keepdims=True)
        m0 = np.minimum(lo*a, hi*a).sum(axis=1, keepdims=True)
        m1 = np.maximum(lo*a, hi*a).sum(axis=1, keepdims=True)
        return hi, 3*hi*np.maximum(abs(a - m0), abs(a - m1))
    # Cardinal partition sums to one for |x| <= 3 in this layout.
    p, q = np.maximum(2 - near, 0.), np.maximum(1 - near, 0.)
    return (p**3 - 4*q**3)/6, np.minimum(p*p/2, 2/3)


def envelope(field):
    """Bound projection, illumination and albedo between sampled nodes via local Taylor polynomials."""
    if (not np.array_equal(field.centers, grid) or not np.all(field.mass == 1)
            or field.scale != (1/np.sqrt(3) if field.kernel == "gaussian" else 1.)):
        raise ValueError("only for registered layout")
    d = 1/32
    x, y = np.meshgrid(np.arange(-3 + d, 3, 2*d), np.arange(-1.5 + d, 1.5, 2*d))
    mid = np.column_stack((x.ravel(), y.ravel()))
    anchor = field.jets(mid)[0]
    maxima = np.zeros(3)
    minimum = np.inf
    c = np.zeros((len(grid), 2, 6))
    c[:, :, :field.c.shape[2]] = field.c
    val, gx, gy, xx, xy, yy = c.transpose(2, 0, 1)
    for i in range(0, len(mid), 128):
        p, t = mid[i:i + 128], anchor[i:i + 128]
        ax, bx = _axis_bounds(p[:, 0], d, field.kernel)
        ay, by = _axis_bounds(p[:, 1], d, field.kernel)

        def product(l, r):
            return (l[:, :, None]*r[:, None, :]).reshape(len(l), -1, 1)

        w, wx, wy = product(ay, ax), product(ay, bx), product(by, ax)
        a = p[:, None, 0:1] - grid[:, 0:1]
        b = p[:, None, 1:2] - grid[:, 1:2]
        v = val + gx*a + gy*b + xx*a*a/2 + xy*a*b + yy*b*b/2
        dx, dy = gx + xx*a + xy*b, gy + xy*a + yy*b
        # Subtract one common affine Taylor polynomial before bounding weight derivatives.
        tx, ty = abs(dx - t[:, 1:2]), abs(dy - t[:, 2:3])
        err = abs(v - t[:, :1]) + d*(tx + ty) + .5*d*d*(abs(xx) + 2*abs(xy) + abs(yy))
        dev = d*(abs(t[:, 1]) + abs(t[:, 2])) + (w*err).sum(axis=1)
        minimum = min(minimum, float((t[:, 0, 1] - dev[:, 1]).min()))
        sx = (wx*err + w*(tx + d*(abs(xx) + abs(xy)))).sum(axis=1)
        sy = (wy*err + w*(ty + d*(abs(xy) + abs(yy)))).sum(axis=1)
        maxima = np.maximum(maxima, [(abs(t[:, 0, 0]) + dev[:, 0]).max(),
                                      (abs(t[:, 1, 0]) + sx[:, 0]).max(),
                                      (abs(t[:, 2, 0]) + sy[:, 0]).max()])
    h, hx, hy = map(float, maxima)
    s = max(abs(v.s) for v in views)
    return {"J_min": 1 - s*hx, "sun_numerator_min": 1 - .25*hx - .35*hy,
            "edge_margin_m": 1 - s*h, "rho_min": minimum, "abs_z_zx_zy_max": [h, hx, hy]}
