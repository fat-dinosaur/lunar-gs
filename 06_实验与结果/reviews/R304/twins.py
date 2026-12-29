"""Project paired counter-worlds through full 3D rays and extrinsics."""
from math import atan, atan2, degrees, hypot, sqrt
from model import B, F, dot, mul, rotate_y, sub, unit


def proj(p):
    x, y, z = p
    if z <= 0:
        raise ArithmeticError("behind camera")
    return (F*x/z, F*y/z)


def reproject(p, origin, angle, left, right):
    if abs(hypot(*origin)-B) > 1e-10:
        raise ArithmeticError("baseline length")
    q = rotate_y(sub(p, origin), -angle)
    return max(hypot(*sub(proj(p), left)), hypot(*sub(proj(q), right)))


def row(m, d=160., amplitude=.4, q0=.2):
    """Nominal row only. Directions for the right eye are rotated about its centre."""
    w = d/F
    out = []
    for lam in (-amplitude/F, amplitude/F):
        p, err, ds = [], [], []
        for j in range(m+1):
            q = q0+j/F
            x = q+w
            inv = w-lam*(1+q*q)/(1-lam*q)
            pos = mul(B/inv, (x, 0., 1.))
            p.append(pos)
            ds.append(F*inv)
            err.append(reproject(pos, (B, 0., 0.), atan(lam), (F*x, 0.), (F*q, 0.)))
        out.append(dict(yaw_deg=degrees(atan(lam)), depth_factor_px=[ds[0], ds[-1]],
                        height_mm=p[0][2]-p[-1][2], max_error_px=max(err)))
    return dict(gap_px=m, d_px=d, nominal_height_mm=0., twins=out,
                off_row_y_difference_at_300px=2*300*q0*amplitude/F/sqrt(1+(amplitude/F)**2))


def patch(m, d=160., k=.6, t=.2/F, a=.15):
    """Planar open-set ambiguity. Actual baseline lengths and intrinsics agree."""
    c, s = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    mu = hypot(c-k, s)
    o1 = (B, 0., 0.)
    o2 = mul(B/mu, (1-k*c, 0., k*s))
    n = unit((-1., -1., -a))
    x0 = (d/F-(1+k)*t)/(1-k)
    errors = []
    h1, h2, align = [], [], []
    for j in range(m+1):
        x = x0+j/F
        if x <= t:
            raise ArithmeticError("invalid domain")
        for y in (-a, 0., .2):
            ray = (x, y, 1.)
            z1 = B/((1-k)*x+(1+k)*t)
            z2 = B/(mu*(x-t))
            p1, p2 = mul(z1, ray), mul(z2, ray)
            left, right = (F*x, F*y), (F*(k*x-(1+k)*t), F*y)
            errors += [reproject(p1, o1, 0., left, right),
                       reproject(p2, o2, 2*atan(t), left, right)]
            if y == -a:
                h1.append(dot(n, p1))
                h2.append(dot(n, p2))
                align.append(F*B/z2-F*B/z1)
    return dict(gap_px=m, d_px=d, observed_d2=d+(1-k)*m, n=n,
                yaw_deg=degrees(2*atan(t)), baseline_direction_deg=degrees(atan2(o2[2], o2[0])),
                centre_difference_mm=hypot(*sub(o1, o2)),
                effective_disparity_change_px=[align[0], align[-1]],
                height_mm=[h1[-1]-h1[0], h2[-1]-h2[0]], max_error_px=max(errors))


def sliding_plane(m, d=160., g=.025, shift=.4):
    """Move the entire rig parallel to a plane. Reprojection and material check."""
    tx = -shift*B/(d+g*shift)
    tz = -g*F*tx/d
    errors, motion, e = [], [], []
    for u in (0., float(m)):
        p = mul(B/(d+g*u), (u, 0., F))
        q = sub(p, (tx, 0., tz))
        l = proj(q)[0]
        r = proj(sub(q, (B, 0., 0.)))[0]
        motion.append(l-u)
        e.append((l-r)-(d+g*u))
        errors.append(abs(l-r-(d+g*l)))
    return dict(gap_px=m, g=g, camera_shift_mm=(tx, 0., tz), image_shift_px=motion,
                material_disparity_change_px=e, grid_residual_px=max(errors))


def examples():
    return {name: [make(m) for m in (4, 16)]
            for name, make in (("row", row), ("patch", patch), ("sliding_plane", sliding_plane))}
