"""Local necessary widths and per-row spherical enclosures. No image access."""
import math

import numpy as np


def affine_width(A, spans, search_m, possible_m, line_px, guard_m, halo_px):
    """Return E,N widths in metres for a linear camera [J | a] in ENU.

    search_m and possible_m are full height diameters, not half ranges.
    An outer half pixel on each side belongs to the raw detector support.
    """
    A = np.asarray(A, float)
    v = np.asarray([*spans, search_m, possible_m, guard_m, halo_px, abs(line_px)], float)
    if (A.shape != (2, 3) or v.shape != (7,) or not np.isfinite(A).all()
            or not np.isfinite(v).all() or np.any(v < 0)
            or np.linalg.cond(A[:, :2]) > 1.e6):
        raise ValueError("finite nonnegative widths and a stable ENU camera required")
    J, a = A[:, :2], A[:, 2]
    M = np.linalg.inv(J)
    slope = -M @ a
    drift = M[:, 1]*line_px
    base = np.abs(M) @ np.full(2, 2*halo_px+1.) + np.abs(drift) + 2*guard_m
    rect = np.abs(M) @ (np.abs(J) @ spans + np.abs(a)*search_m)
    return dict(slope=slope, line_shift_m=drift,
                lower_m=np.asarray(spans)+np.abs(slope)*(search_m+possible_m)+base,
                rect_m=rect+np.abs(slope)*possible_m+base,
                fixed_m=np.asarray(spans)+base,
                tilt_deg=math.degrees(math.atan(float(np.linalg.norm(slope)))),
                azimuth_deg=math.degrees(math.atan2(*slope)) % 360.)


def height_cap(width_m, fixed_m, slope):
    """Necessary upper limit on the common full height span. None = no constraint."""
    if not all(math.isfinite(x) for x in (width_m, fixed_m, slope)) or min(width_m, fixed_m) < 0:
        raise ValueError("invalid budget")
    if width_m <= fixed_m:
        return 0.
    return (width_m-fixed_m)/(2*abs(slope)) if slope else None


def _near(a, b, c):
    """Smaller positive root of a*t²+2*b*t+c=0, increasing in a,b,c."""
    disc = b*b-a*c
    if not (np.all(c > 0) and np.all(b < 0) and np.all(disc > 0)):
        raise ValueError("invalid or grazing ray interval")
    return c/(-b+np.sqrt(disc))


def _positive_geometry(lo, hi, lon):
    """Cartesian interval in the site's meridian basis -> geographic box."""
    xmin, ymin, zmin = np.moveaxis(lo, -1, 0)
    xmax, ymax, zmax = np.moveaxis(hi, -1, 0)
    if not (np.all(xmin > 0) and np.all(zmin > 0) and np.all(hi >= lo)):
        raise ValueError("outside local positive-latitude regime")
    west = np.arctan2(ymin, np.where(ymin < 0, xmin, xmax)).min()
    east = np.arctan2(ymax, np.where(ymax > 0, xmin, xmax)).max()
    south = np.arctan2(zmin, np.hypot(xmax, np.maximum(abs(ymin), abs(ymax)))).min()
    north = np.arctan2(zmax, xmin).max()
    return np.degrees([west, east, south, north])+[lon, lon, 0., 0.]


def spherical_boxes(cam, rect, bias, radii, lon):
    """Two nested boxes. Inner box witnessed by actual native centre rays.
    Outer interval includes all samples and radii for each row centre and
    half-row time, under both corrected and nominal CDR interpretations.
    """
    left, top, right, bottom = rect
    if not (isinstance(bias, int) and left < right and top < bottom
            and 0 < radii[0] < radii[1] and np.isfinite(radii).all()):
        raise ValueError("invalid rectangle or radial interval")
    start, end = min(top, top-bias), max(bottom, bottom-bias)
    if left < cam.span[0] or right > cam.span[1] or start < 0 or end > cam.nl:
        raise ValueError("science frame")
    lines = np.arange(start-.5, end, .5)
    lines[-1] = np.nextafter(lines[-1], -np.inf)
    pos, rot = (np.stack(x) for x in zip(*(cam.pose(row) for row in lines)))
    w = math.radians(lon)
    c, s = math.cos(w), math.sin(w)
    basis = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    pos = pos @ basis
    v, d = rot[:, :, 1] @ basis, rot[:, :, 2] @ basis
    if not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), rtol=0, atol=1.e-12):
        raise ValueError("camera rotations")
    rr = np.sum(pos*pos, axis=1)[:, None]

    def tangent(samples):
        y = cam.pitch*(samples+1-cam.bore)
        if np.max(abs(cam.k*y*y)) >= 1:
            raise ValueError("non-monotone detector")
        return y/(cam.f*(1+cam.k*y*y))

    # Divide the column continuum to tighten bounds on c dot d and |d|².
    q = tangent(np.linspace(left-.5, right-.5, 33))
    D = d[:, None, :]+v[:, None, :]*q[:, None]
    b = np.sum(pos[:, None, :]*D, axis=2)
    q0, q1 = q[:-1], q[1:]
    amin = 1+np.where(q0*q1 <= 0, 0., np.minimum(q0*q0, q1*q1))
    amax = 1+np.maximum(q0*q0, q1*q1)
    t0 = _near(amin, np.minimum(b[:, :-1], b[:, 1:]), rr-radii[1]**2)
    t1 = _near(amax, np.maximum(b[:, :-1], b[:, 1:]), rr-radii[0]**2)
    low = np.minimum(D[:, :-1], D[:, 1:])
    high = np.maximum(D[:, :-1], D[:, 1:])
    lo = pos[:, None, :]+low*np.where(low < 0, t1[..., None], t0[..., None])
    hi = pos[:, None, :]+high*np.where(high > 0, t1[..., None], t0[..., None])
    outer = _positive_geometry(lo, hi, lon)

    # Independent lower witness. Do not convert an upper enclosure into a lower bound.
    witnesses = []
    for row in {top, bottom-1, top-bias, bottom-1-bias}:
        for sample in (left, right-1):
            ray = cam.ray(sample, row)
            witnesses.extend(ray.intercept(r) @ basis for r in radii)
    x, y, z = np.array(witnesses).T
    u = lon+np.degrees(np.arctan2(y, x))
    vlat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    inner = np.array([u.min(), u.max(), vlat.min(), vlat.max()])
    if np.any((outer-inner)*[1, -1, 1, -1] > 1.e-10):
        raise ValueError("ray witness outside enclosure")
    return inner, outer


def shrink_test(box, allowed, guard_m, r_min):
    """Strict containment of the union after adding a spherical guard per side."""
    w, e, s, n = np.asarray(box, float)
    if not (0 <= w <= e < 360 and -90 < s <= n < 90
            and 0 <= guard_m < r_min and math.isfinite(r_min)):
        raise ValueError("invalid spherical bounds")
    dy = guard_m/r_min
    phi = math.radians(max(abs(s), abs(n)))
    if phi+dy >= math.pi/2:
        raise ValueError("polar guard")
    dx = math.degrees(math.asin(math.sin(dy)/math.cos(phi)))
    dy = math.degrees(dy)
    grown = [float(w-dx), float(e+dx), float(s-dy), float(n+dy)]
    if not (allowed[0] < grown[0] <= grown[1] < allowed[1]
            and allowed[2] < grown[2] <= grown[3] < allowed[3]):
        raise ValueError("support touches boundary")
    return grown
