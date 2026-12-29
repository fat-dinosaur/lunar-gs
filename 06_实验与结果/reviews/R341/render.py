"""R341 independent CPU refold of the frozen R330 convention, no scene references."""
import numpy as np

F, B = 2073.606492738691, .30156027102057065
H, W = 385, 1281
CAL = (640.2096481323242, 192.08238983154297)
CTR = (640., 192.)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def file_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def ply(path, n, degree):
    fields = ("x y z nx ny nz".split()+["f_dc_"+str(i) for i in range(3)]
              +["f_rest_"+str(i) for i in range(45)]+["opacity"]+
              ["scale_"+str(i) for i in range(3)]+["rot_"+str(i) for i in range(4)])
    raw = path.read_bytes()
    head, sep, data = raw.partition(b"end_header\n")
    keys = ["ply", "format binary_little_endian 1.0", "element vertex "+str(n)]
    check(sep and head.decode("ascii").splitlines() ==
          keys+["property float "+k for k in fields], "PLY fields")
    a = np.frombuffer(data, "<f4").reshape(n, len(fields)).astype(float)
    check(np.isfinite(a).all() and degree in (0, 1), "PLY values")
    q = a[:, 58:]
    check(np.all(np.linalg.norm(q, axis=1) > 1e-10), "raw quaternion")
    sh = a[:, 9:54].reshape(n, 3, 15)
    check(np.count_nonzero(sh[:, :, 3*degree:]) == 0, "inactive SH")
    return dict(xyz=a[:, :3], scale=np.exp(a[:, 55:58]),
                quat=q/np.linalg.norm(q, axis=1, keepdims=True),
                alpha=1/(1+np.exp(-a[:, 54])),
                dc=.5+.28209479177387814*a[:, 6:9], sh=sh[:, :, :3])


def check_field(field):
    n = len(field["xyz"])
    for k, dim in (("xyz", 3), ("scale", 3), ("quat", 4), ("alpha", None), ("gray", None)):
        a = field[k]
        check(a.shape == ((n, dim) if dim else (n,)) and np.isfinite(a).all(), k)
    check((field["scale"] > 0).all() and (field["xyz"][:, 2] > .2).all(), "positive")
    check(all(((field[k] >= 0) & (field[k] <= 1)).all() for k in ("alpha", "gray")), "unit")
    check(np.allclose(np.linalg.norm(field["quat"], axis=1), 1, rtol=0, atol=1e-6), "unit q")
    check(len(np.unique(field["id"])) == n, "unique id")
    return n


def eye(field, right, export=False):
    v = field["xyz"].astype(float)
    if right:
        # R330 eye export uses the calibration, its CPU projector the float32 camera.
        v[:, 0] -= B if export else float(np.float32(B))
    if "sh" in field:
        unit = v/np.linalg.norm(v, axis=1, keepdims=True)
        terms = unit[:, [1, 2, 0]]*[-1., 1., -1.]
        rgb = field["dc"] + .4886025119029199*np.einsum("ijk,ik->ij", field["sh"], terms)
        color = np.maximum(rgb, 0)
    else:
        color = field["gray"].astype(float)[:, None]
    return v, color


def covariance(q, scale):
    # Quaternion to matrix via I + 2(w [v]x + [v]x²), active wxyz convention.
    u = q/np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = u.T
    skew = np.zeros((len(q), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -z, y, -x
    skew = skew-skew.transpose(0, 2, 1)
    rot = np.eye(3)+2*(w[:, None, None]*skew+skew@skew)
    root = rot*scale[:, None, :]
    return root@root.transpose(0, 2, 1)


def project(field, principal, right=False):
    v, color = eye(field, right)
    z = v[:, 2]
    op = field["alpha"].astype(float)
    cov = covariance(field["quat"].astype(float), field["scale"].astype(float))
    mean = principal+F*v[:, :2]/(z[:, None]+1.e-7)
    # Keep the fixed symmetric FOV clamp even in the one-factor principal-point check.
    limit = 1.3*np.array([W, H])/(2*F)
    j = np.broadcast_to(np.eye(2, 3), (len(z), 2, 3)).copy()
    j[:, :, 2] = -np.clip(v[:, :2]/z[:, None], -limit, limit)
    j *= (F/z)[:, None, None]
    c = j@cov@j.transpose(0, 2, 1)+.3*np.eye(2)
    tr = (c[:, 0, 0]+c[:, 1, 1])/2
    det = c[:, 0, 0]*c[:, 1, 1]-c[:, 0, 1]*c[:, 1, 0]
    check((det > 0).all(), "footprint")
    rad = np.ceil(3*np.sqrt(tr+np.sqrt(np.maximum(.1, tr*tr-det))))[:, None]
    xx, xy, yy = (c[:, 1, 1]/det, -c[:, 0, 1]/det, c[:, 0, 0]/det)
    # Per-tile inclusion follows C truncation toward zero, not rounding to centres.
    lo = np.trunc((mean-rad)/16).astype(int)
    hi = np.trunc((mean+rad+15)/16).astype(int)
    order = np.argsort(z, kind="stable")
    features = np.column_stack((np.ones(len(z)), z, 1/z, color))
    out = np.zeros((H, W, features.shape[1]))
    for iy in range(0, H, 16):
        ty = iy//16
        rows = order[(lo[order, 1] <= ty) & (ty < hi[order, 1])]
        for ix in range(0, W, 16):
            tx = ix//16
            use = rows[(lo[rows, 0] <= tx) & (tx < hi[rows, 0])]
            if not use.size:
                continue
            tile = out[iy:iy+16, ix:ix+16]
            dy, dx = np.indices(tile.shape[:2]).reshape(2, -1)
            x = dx+ix-mean[use, 0, None]
            y = dy+iy-mean[use, 1, None]
            power = -.5*(xx[use, None]*x*x+yy[use, None]*y*y)-xy[use, None]*x*y
            a = np.minimum(.99, op[use, None]*np.exp(power))
            a[(a < 1/255) | (power > 0)] = 0.
            after = np.cumprod(1-a, axis=0)
            a[1:] *= after[:-1]
            a[after < 1.e-4] = 0
            tile[:] = (a.T@features[use]).reshape(tile.shape)
    alpha, az, inv = out[:, :, :3].transpose(2, 0, 1)
    mask = alpha > 0
    avg = np.divide(az, alpha, out=np.full_like(az, np.nan), where=mask)
    harm = np.divide(alpha, inv, out=np.full_like(az, np.nan), where=mask)
    check((avg[mask]+1.e-10 >= harm[mask]).all(), "AM-HM")
    rgb = np.clip(out[:, :, 3:], 0., 1.)
    return dict(alpha=alpha, mean_m=avg, depth_m=harm, invdepth=inv, rgb=rgb)


def compare(out, pack, rgb):
    row = {}
    for k in ("mean_m", "depth_m", "alpha", "invdepth"):
        a, b = out[k].astype("<f4"), pack[k]
        check(a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), "support "+k)
        row[k+"_neq"] = int(np.sum((a != b) & np.isfinite(a)))
        row[k+"_max"] = float(np.nanmax(abs(a.astype(float)-b)))
        check(row[k+"_max"] < (2e-6 if k.endswith("_m") else 2e-7), "projection "+k)
    error = abs(out["rgb"]-rgb)
    row.update(rgb_mae=float(error.mean()), rgb_max=float(error.max()))
    check(error.max() < 1/255., "official RGB")
    return row
