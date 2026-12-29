"""R334. Standalone CPU audit of a complete XYZ ellipsoid NPZ. No trainer imports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

F, B = 2073.606492738691, 0.30156027102057065
CX, CY = 640.2096481323242, 192.082389831543
W, H = 1281, 385
PIXELS = ((640, 192), (320, 96), (960, 96), (320, 288), (960, 288))
SHA = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
SHAPES = dict(xyz=(3,), scale=(3,), quat=(4,), alpha=(), gray=(), id=(), parent=(), born=())
BLOCK = 16384
MAX_N = 2_000_000
MODES = ("ideal", "plus03_cap099_min1over255")


class Failure(ValueError):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage = stage


def need(condition, detail, stage="schema"):
    if not condition:
        raise Failure(stage, detail)


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load_field(path):
    """Load only required NPZ members, bound allocations and keep integer IDs exact."""
    with ZipFile(path) as z:
        names = z.namelist()
        need(len(set(names)) == len(names), "duplicate member")
        need(all(k.endswith(".npy") and "/" not in k and "\\" not in k for k in names),
             "expected flat NPZ")
        count, data = None, {}
        for k, tail in SHAPES.items():
            key = k + ".npy"
            need(key in names, "missing " + k)
            with z.open(key) as f:
                version = np.lib.format.read_magic(f)
                need(version in ((1, 0), (2, 0)), "unsupported npy version", "resource")
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = reader(f)
                need(len(shape) == 1 + len(tail) and shape[1:] == tail, "shape " + k)
                need(shape[0] > 0, "empty field")
                need(shape[0] <= MAX_N, "over two million rows", "resource")
                if count is None:
                    count = shape[0]
                need(shape[0] == count, "length " + k)
                integral = k in ("id", "parent", "born")
                need(dtype.kind in ("iu" if integral else "f"), "dtype " + k)
                need(dtype.itemsize <= 8, "unsupported precision " + k, "resource")
                size = int(np.prod(shape)) * dtype.itemsize
                need(f.tell()+size == z.getinfo(key).file_size, "payload length " + k)
            with z.open(key) as f:
                a = np.lib.format.read_array(f, allow_pickle=False)
            need(np.isfinite(a).all(), "nonfinite " + k)
            if integral:
                need(int(a.max()) <= 2**63-1, "integer beyond signed 64 bit " + k, "resource")
                a = a.astype(np.int64, copy=False)
            data[k] = a
    return data, len(names)-len(data)


def lineage(data, initial):
    ids, pa, born = (data[k] for k in ("id", "parent", "born"))
    need(ids.min() >= 0 and born.min() >= 0 and pa.min() >= -1, "negative identity or birth")
    need(not (ids == pa).any(), "self parent")
    need(not initial or (pa == -1).all(), "non-root in initial field")
    n = len(ids)
    order = ids.argsort()
    ordered = ids[order]
    need((ordered[1:] > ordered[:-1]).all(), "duplicate id")
    pos = np.searchsorted(ordered, pa).clip(max=n-1)
    parent = np.where(ordered[pos] == pa, order[pos], n)
    known = parent != n
    roots = int((pa == -1).sum())
    later = int((born[parent[known]] > born[known]).sum())
    if known.any():
        # Pointer doubling. Any extant ancestor after >=N steps implies a cycle.
        links = np.append(parent, n)
        for _ in range(n.bit_length()):
            links = links[links]
            if not (links != n).any():
                break
        need((links == n).all(), "parent cycle")
    return dict(roots=roots, parent_present=int(known.sum()), parent_absent=n-roots-int(known.sum()),
                parent_born_later=later, birth_min=int(born.min()), birth_max=int(born.max()))


def bounds(a):
    return [float(np.min(a)), float(np.max(a))]


def validate(data):
    x, s = data["xyz"], data["scale"]
    need((s > 0).all(), "scale must be positive")
    need((x[:, 2] > 0).all(), "nonpositive Z", "forward")
    for k in ("alpha", "gray"):
        need(data[k].min() >= 0 and data[k].max() <= 1, k + " outside [0,1]")
    return dict(n=len(s), xyz_m=[bounds(v) for v in x.T], axis_sd_m=[bounds(v) for v in s.T],
                gray=bounds(data["gray"]), alpha=bounds(data["alpha"]),
                transparent=int((data["alpha"] == 0).sum()), opaque=int((data["alpha"] == 1).sum()))


def observation(path):
    """Optional A_30 only. No scan, ROI or evaluation fields."""
    need(sha(path) == SHA, "wrong image archive", "input")
    with np.load(path, allow_pickle=False) as z:
        K = z["K"]
        expect = np.array([[F, 0., CX+326], [0., F, CY+408], [0., 0., 1.]])
        need(K.shape == (3, 3) and np.allclose(K, expect, rtol=0, atol=1e-9),
             "wrong global K", "input")
        need(abs(z["baseline_m"].item()-B) <= 1e-13, "wrong baseline", "input")
        out = {}
        for eye in ("left", "right"):
            img, ok = z[eye], z["valid_"+eye]
            need(img.shape == ok.shape == (1216, 1936) and img.dtype == np.uint16
                 and ok.dtype == bool, "wrong image layout", "input")
            dn, mask = (a[408:793, 326:1607] for a in (img, ok))
            need(dn.shape == (H, W) and dn.max() <= 4095, "wrong DN", "input")
            out[eye] = (int(mask.sum()), [float(np.sqrt(dn[v, u]/4095.)) if mask[v, u] else None
                                           for u, v in PIXELS])
    need(sha(path) == SHA, "image changed while reading", "input")
    return out


def rotation(q):
    """Active local-to-camera rotation. Input is unit wxyz."""
    w, x, y, z = q.T
    rows = [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
    return np.stack(rows, axis=-1).reshape(-1, 3, 3)


def transpose(a):
    return a.swapaxes(1, 2)


def worst(a):
    return float(np.max(np.abs(a)))


def relative(a, b):
    return float((np.max(abs(a-b), axis=(1, 2))/np.max(abs(b), axis=(1, 2))).max())


def ellipsoid(scale, quat):
    scale, quat = np.asarray(scale, float), np.asarray(quat, float)
    norm = np.linalg.norm(quat, axis=1)
    gap = worst(norm-1.)
    need(gap <= 1e-5, "unit quaternion required")
    r = rotation(quat/norm[:, None])
    orth = worst(r @ transpose(r)-np.eye(3))
    det = worst(np.linalg.det(r)-1.)
    factor = r*scale[:, None, :]
    cov = factor @ transpose(factor)
    eig = np.linalg.eigvalsh(cov)
    need(np.isfinite(eig).all() and eig.min() > 0, "3D not numerically SPD", "numeric")
    spec = worst((eig-np.sort(scale**2, axis=1))/eig[:, -1:])
    need(max(orth, det, spec) <= 1e-10, "3D spectral or rotation error", "numeric")
    return cov, factor, dict(norm_error=gap, rotation_error=orth, determinant_error=det,
                             spectrum_error=spec, axis_ratio=float((scale.max(1)/scale.min(1)).max()))


def project(xyz, cov, eye):
    """Return (pixel means, unregularized pixel covariance, Jacobian) for one eye."""
    x, y, z = np.asarray(xyz, float).T
    m = np.column_stack(((x-eye)/z, y/z))
    uv = m*F+[CX, CY]
    j = np.zeros((len(z), 2, 3))
    j[:, 0, 0] = j[:, 1, 1] = 1.
    j[:, :, 2] = -m
    j *= (F/z)[:, None, None]
    return uv, j @ cov @ transpose(j), j


def geometry(xyz, scale, quat):
    cov, factor, err = ellipsoid(scale, quat)
    views = []
    for eye in (0., B):
        uv, c, j = project(xyz, cov, eye)
        p = j @ factor
        rel = max(relative(c, p @ transpose(p)), relative(c, transpose(c)))
        need(rel <= 1e-10, "2D covariance disagreement", "numeric")
        err["projection_error"] = max(err.get("projection_error", 0.), rel)
        c = .5*(c+transpose(c))
        eigen = np.linalg.eigvalsh(c)
        need(np.isfinite(uv).all() and np.isfinite(eigen).all() and eigen.min() > 0.,
             "2D not numerically SPD", "numeric")
        views.append((uv, c, eigen))
    left, right = (v[0] for v in views)
    d = left[:, 0] - right[:, 0]
    need((d > 0).all() and np.array_equal(left[:, 1], right[:, 1]), "epipolar sign/row", "numeric")
    z = np.asarray(xyz[:, 2], float)
    err.update(disparity_rel=worst(d/(F*B/z)-1.), depth_rel=worst(F*B/d/z-1.))
    need(max(err["depth_rel"], err["disparity_rel"]) <= 1e-8, "stereo cancellation", "numeric")
    return views, d, err


def mix(state, uv, cov, alpha, gray, pixels=PIXELS):
    """Already front-to-back, no early stop or tile culling. State[mode,pixel]=[I,T]."""
    # Inverse via Cholesky to avoid subtracting two nearly equal determinant terms.
    for mode in range(2):
        c = cov if not mode else cov+.3*np.eye(2)
        l = np.linalg.cholesky(c)
        for n, (u, v) in enumerate(pixels):
            dx = (u-uv[:, 0])/l[:, 0, 0]
            dy = (v-uv[:, 1]-l[:, 1, 0]*dx)/l[:, 1, 1]
            a = alpha*np.exp(-.5*(dx*dx+dy*dy))
            if mode:
                a = np.where(a >= 1/255., np.minimum(a, .99), 0.)
            after = np.cumprod(1.-a)
            prior = np.empty_like(a)
            prior[0], prior[1:] = 1., after[:-1]
            state[mode, n, 0] += state[mode, n, 1]*np.dot(prior*a, gray)
            state[mode, n, 1] *= after[-1]

def extend(record, name, values):
    lo, hi = bounds(values)
    x, y = record.get(name, (np.inf, -np.inf))
    record[name] = [min(x, lo), max(y, hi)]


def _run(path, initial, images):
    digest = sha(path)
    data, extras = load_field(path)
    need(sha(path) == digest, "field changed while reading", "input")
    out = dict(schema="R334.1", sha256=digest, initial=initial, unchecked_extras=extras,
               camera=dict(width=W, height=H, focal_px=F, cx=CX, cy=CY, baseline_m=B),
               field=validate(data), genealogy=lineage(data, initial), worst={}, pixels_uv=PIXELS,
               image_sha256=None if images is None else SHA)
    obs = None if images is None else observation(images)
    # Stable tie-break independent of file order and chunk boundaries.
    order = np.lexsort((data["id"], data["xyz"][:, 2]))
    eyes = ("left", "right")
    state = np.zeros((2, 2, len(PIXELS), 2))
    state[..., 1] = 1.
    for e in eyes:
        out[e] = dict(centers_in_crop=0)
    both = 0
    for start in range(0, len(order), BLOCK):
        take = order[start:start+BLOCK]
        xyz, scale, quat, alpha, gray = (np.asarray(data[k][take], float)
                                         for k in ("xyz", "scale", "quat", "alpha", "gray"))
        views, disp, err = geometry(xyz, scale, quat)
        extend(out["field"], "disparity_px", disp)
        extend(out["field"], "eigenvalues_m2", scale**2)
        for name, v in err.items():
            out["worst"][name] = max(out["worst"].get(name, 0.), v)
        inside = np.ones(len(take), bool)
        for i, (uv, c, eig) in enumerate(views):
            eye = out[eyes[i]]
            for key, arr in (("u_px", uv[:, 0]), ("v_px", uv[:, 1]), ("eigenvalues_px2", eig)):
                extend(eye, key, arr)
            hits = ((uv >= [-.5, -.5]) & (uv < [W-.5, H-.5])).all(1)
            inside &= hits
            eye["centers_in_crop"] += int(hits.sum())
            mix(state[i], uv, c, alpha, gray)
        both += int(inside.sum())
    need(np.isfinite(state).all() and state.min() >= 0. and state.max() <= 1.+1e-10,
         "invalid composite", "numeric")
    out["both_centers_in_crop"] = both
    for i, key in enumerate(eyes):
        for j, mode in enumerate(MODES):
            gray, trans = state[i, j].T
            d = out[key][mode] = dict(gray=gray.tolist(), transmittance=trans.tolist())
            if obs is not None:
                count, measured = obs[key]
                diffs = [abs(g-m) for g, m in zip(gray, measured, strict=True) if m is not None]
                out[key]["valid_training_pixels"] = count
                d.update(valid_probes=len(diffs), probe_mae=float(np.mean(diffs)) if diffs else None)
    out["ok"] = True
    return out


def check_field(path, *, initial=False, images=None):
    """Check all rows. Malformed inputs, numerical failures and unsupported sizes are distinct."""
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise", under="ignore"):
            return _run(Path(path), initial, images)
    except Failure as e:
        return dict(ok=False, stage=e.stage, reason=str(e))
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return dict(ok=False, stage="numeric", reason="unstable float64 geometry or composite")
    except (BadZipFile, EOFError, KeyError, ValueError, OSError, RuntimeError) as e:
        return dict(ok=False, stage="file", reason=type(e).__name__)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--initial", action="store_true", help="all parents must be -1")
    p.add_argument("--images", type=Path, help="only the E044 A_30 archive")
    a = p.parse_args()
    result = check_field(a.field, initial=a.initial, images=a.images)
    body = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    with a.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(body+"\n")
    print("R334", "OK" if result["ok"] else result["stage"], result.get("reason", ""))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
