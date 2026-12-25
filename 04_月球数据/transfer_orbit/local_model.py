"""Local prediction on east, south, up axes. Numerical tests use physical scan-line projection."""
import numpy as np

from geometry import basis
from runtime import DEV, PAIRS, R, require


def derivative(cam, origin, axes, b, step=1.):
    """Differentiate the zero cross-scan focal coordinate; use actual ET spacing."""
    s, l = b
    def focal(line):
        c, rot = cam.pose(line)
        return rot.T@(origin-c)
    _, y, z = focal(l)
    v = (focal(l+step)-focal(l-step)) * cam.period / (cam.et(l+step)-cam.et(l-step))
    f = cam.pose(l)[1].T @ axes
    dl = -f[0]/v[0]
    _, dy, dz = f + np.outer(v, dl)
    k = cam.k*(cam.pitch*(s+1-cam.bore))**2
    ds = cam.f*(dy-y*dz/z)*(1+k)**2/(z*cam.pitch*(1-k))
    return np.stack((ds, dl))


def features(xyz):
    x, y, z = xyz.T
    return np.column_stack((x*x, x*y, y*y, x*z, y*z, z*z))


def grid(radii, n, levels, phase=0.):
    az = (np.arange(n)+phase)*(2*np.pi/n)
    return np.array([[r*np.cos(a), r*np.sin(a), z] for r in radii for a in az for z in levels])


def correction(cam, radius, origin, axes, b, a):
    t = grid(np.array([.43, .73, .97])*radius, 16, [-11.5, 0, 11.5], .25)
    err = np.array([cam.project(p) for p in origin+t @ axes.T])-b-t @ a.T
    q, _, rank, _ = np.linalg.lstsq(features(t), err, rcond=None)
    require(rank == 6, "quadratic rank")
    return q.T


def invert(uv, b, a, q):
    rhs = uv-b
    p = rhs @ np.linalg.pinv(a).T
    if q is not None:
        # Fixed point: subtract the small quadratic term and solve the same 4x3 system.
        for _ in range(12):
            old = p
            p = (rhs-features(p)@q.T) @ np.linalg.pinv(a).T
            if np.max(abs(p-old)) < 1e-9:
                break
        else:
            raise ArithmeticError("local inversion did not converge")
    return p


def local_model(pb, cams, h, table):
    lat, lon = DEV["center_lat_lon_e_deg"]
    origin = pb.geocentric(lat, lon, R+h)
    axes = basis(origin)
    model = dict(schema="a11-affine-1", solution="grail", frame=pb.FRAME,
                 anchor="GB-2011-local", lat_lon_e_deg=[lat, lon], height_m=h, reference_radius_m=R,
                 origin_m=origin.tolist(), axes=axes.tolist(),
                 xyz="east,south,radial_up (m); moon_xyz_m = origin_m + axes @ xyz",
                 uv="sample,line (px); 0-based CDR pixel centers; bounds_px=[lo,hi) per axis",
                 projection="b + A @ xyz", pairs=PAIRS, cameras={},
                 Q_terms=["xx", "xy", "yy", "xz", "yz", "zz"])
    radii = DEV["affine_radii_m"]
    levels = list(range(min(DEV["test_up_m"]), max(DEV["test_up_m"])+1))
    rings = [*range(8, 65, 8), *range(80, 129, 16)]
    xyz = np.vstack((grid([0], 1, levels), grid(rings, 48, levels)))
    report = dict(radii_m=radii, heights_m=levels, max_abs_z_m=max(levels), rings_m=rings,
                  azimuth_count=48, views={}, pairs={})
    exact, parameters = {}, {}
    for pid, cam in cams.items():
        b = np.array(cam.project(origin))
        a = derivative(cam, origin, axes, b)
        half = derivative(cam, origin, axes, b, .5)
        fd = np.array([(np.subtract(cam.project(origin+8*d), cam.project(origin-8*d))/16)
                       for d in axes.T]).T
        center = (cam.pose(b[1])[0]-origin) @ axes
        require(np.max(abs(a-fd)) < .0001, pid+" finite difference")
        require(np.max(abs(-np.linalg.solve(a[:, :2], a[:, 2])-center[:2]/center[2])) < 2e-8,
                pid+" ray/Jacobian consistency")
        Q = {str(r): correction(cam, r, origin, axes, b, a) for r in radii}
        parameters[pid] = (b, a, Q)
        lo, hi = [int(table[pid][k]) for k in ("first_line", "stop_line")]
        model["cameras"][pid] = dict(b=b.tolist(), A=a.tolist(), ns=cam.ns, nl=cam.nl,
            bounds_px=[[cam.span[0]-.5, -.5], [cam.span[1]-.5, cam.nl-.5]], period_s=cam.period,
            product_version=pb.SCENES[pid]["PRODUCT_VERSION_ID"], strip_rows=[lo, hi],
            Q={k: z.tolist() for k, z in Q.items()})
        uv = np.array([cam.project(p) for p in origin+xyz @ axes.T])
        exact[pid] = uv
        margin = np.minimum(uv-[24, lo], [5023, hi-1]-uv).min()
        require(margin > 1, "check points outside downloaded strip")
        report["views"][pid] = dict(checks={}, test_margin_px=margin,
                fd8_max_px_m=np.max(abs(a-fd)), half_step_max_px_m=np.max(abs(a-half)))
    for year, pair in PAIRS.items():
        stack = np.vstack([parameters[p][1] for p in pair])
        both = np.concatenate([parameters[p][0] for p in pair])
        require(np.linalg.matrix_rank(stack) == 3, "stereo rank")
        centers = [cams[p].pose(parameters[p][0][1])[0]-origin for p in pair]
        theta = np.degrees(np.arctan2(np.linalg.norm(np.cross(*centers)), centers[0] @ centers[1]))
        checks = {}
        report["pairs"][year] = dict(pids=pair, convergence_deg=theta,
            baseline_m=np.linalg.norm(centers[1]-centers[0]),
            gain_z_m_px=np.linalg.norm(np.linalg.pinv(stack)[2]), checks=checks)
        for radius in radii:
            use = np.linalg.norm(xyz[:, :2], axis=1) <= radius+1e-9
            pts = xyz[use]
            key = str(radius)
            checks[key] = dict(n=len(pts))
            pixels = np.column_stack([exact[p][use] for p in pair])
            for method in ("affine", "quadratic"):
                q = None if method == "affine" else np.vstack([parameters[p][2][key] for p in pair])
                pred = both+pts@stack.T
                if q is not None:
                    pred += features(pts)@q.T
                inside = np.ones(len(pts), bool)
                for i, pid in enumerate(pair):
                    uv = pred[:, 2*i:2*i+2]
                    err = np.linalg.norm(uv-exact[pid][use], axis=1)
                    low, high = model["cameras"][pid]["strip_rows"]
                    inside &= ((uv >= [24, low]) & (uv < [5023, high-1])).all(axis=1)
                    v = report["views"][pid]["checks"].setdefault(key, {})
                    v[method] = dict(max_px_by_z=err.reshape(-1, len(levels)).max(0).tolist(),
                                     max_px=err.max(), p95_px=np.percentile(err, 95))
                diff = invert(pixels, both, stack, q)-pts
                h_err = abs(diff[:, 2])
                checks[key][method] = dict(n_inside=int(inside.sum()),
                    max_abs_dz_m_by_z=h_err.reshape(-1, len(levels)).max(0).tolist(),
                    max_abs_dz_m=h_err.max(), p95_abs_dz_m=np.percentile(h_err, 95),
                    max_xy_m=np.linalg.norm(diff[:, :2], axis=1).max())
    return model, report
