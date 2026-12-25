"""Camera-only exposure index and strictly whitelisted development JPGs."""
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "local/stereo_benchmark"
sys.path.insert(0, str(HERE.parent / "stereo_validation"))
sys.path.insert(0, str(ROOT / "05_算法代码/src"))
import ranges

TARGETS = (1368, 4116, 6858)
R = 1737400.
R_MIN, R_MAX = R-10000, R+10000


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v/norm(v)[..., None]


def save(path, data):
    def scalar(v):
        return v.tolist() if hasattr(v, "tolist") else v
    text = json.dumps(data, default=scalar, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text+"\n", encoding="utf-8", newline="\n")


@dataclass
class Camera:
    K: np.ndarray
    Q: np.ndarray
    C: np.ndarray

    def rays(self, uv):
        q = (uv+.5-self.K[:2, 2])/self.K.diagonal()[:2]
        return np.concatenate([q, np.ones_like(q[..., :1])], axis=-1) @ self.Q.T

    def project(self, xyz):
        p = (xyz-self.C) @ np.linalg.inv(self.Q).T
        return p[..., :2]/p[..., 2:]*self.K.diagonal()[:2]+self.K[:2, 2]-.5, p[..., 2]

    def identity(self):
        pose = np.eye(4)
        pose[:3] = np.column_stack([self.Q, self.C])
        return ranges.digest(np.round(pose, 6).astype("<f8").tobytes())


def camera(z, scene, i):
    raw = z.read(ranges.member(scene, i, "npz"))
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        K, T = [np.asarray(f[key], dtype=float) for key in ("intrinsics", "cam2world")]
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(K, [[618.038696, 0, 256], [0, 618.038696, 256], [0, 0, 1]])
            or not np.allclose(T[3], [0, 0, 0, 1]) or np.linalg.det(T[:3, :3]) <= 0
            or norm((T[:3, :3].T @ T[:3, :3]-np.eye(3)).ravel()) > 1e-5):
        raise ValueError("camera outside this adapter's calibration")
    return Camera(K, T[:3, :3], T[:3, 3])


def archives():
    # Only verify each cached byte range here. No EXR member is opened.
    manifest = json.loads(ranges.MANIFEST.read_text(encoding="utf-8"))
    for scene, (size, n, pin) in ranges.ARCHIVES.items():
        view = ranges.Sparse(scene, ranges.block(scene, size-n, size, pin, False, True))
        spans = manifest[scene]["selected"]
        ids = [i for item in spans for i in item["even_ids"]]
        for item in spans:
            view.blocks[item["start"]] = ranges.block(
                scene, item["start"], item["stop"], item["sha256"], False)
        if scene == "oblique":
            desc = json.loads((HERE.parent / "lunar_studio/protocol.json").read_text(
                encoding="utf-8"))["ranges"][0]
            path = ROOT / "local/lunar_studio" / desc["file"]
            raw = (path if path.exists() else CACHE / desc["file"]).read_bytes()
            if ranges.digest(raw) != desc["sha256"]:
                raise ValueError("pilot head hash mismatch")
            ids.insert(0, 0)
            view.blocks[0] = raw
        if scene == "dynamic":
            from supplement import raw
            view.blocks.update(dict(raw(i) for i in TARGETS))
        with ZipFile(view) as z:
            yield scene, ids, z


def development(z, i):
    if i not in TARGETS:
        raise ValueError("unregistered development key")
    cameras = [camera(z, "dynamic", i+j) for j in range(6)]
    signatures = [a.identity() for a in cameras]
    if signatures != signatures[:2]*3 or signatures[0] == signatures[1]:
        raise ValueError("configuration changes under different lights")
    jpg = [z.read(ranges.member("dynamic", i+j, "jpg")) for j in range(6)]
    if len(set(jpg)) != 6:
        raise ValueError("expected six different images")
    frames = np.array([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
                       for b in jpg])
    if frames.shape != (6, 512, 512):
        raise ValueError("invalid JPG size")
    return cameras[:2], frames.reshape(3, 2, 512, 512), [ranges.digest(b) for b in jpg]


def cap(a):
    """Enclose rays out to first intersection with opaque minimum-radius sphere."""
    r = norm(a.C)
    uv = np.array([[x, y] for x in (-5., 516.) for y in (-5., 516.)])
    rays = a.rays(uv)
    # Conservative over the whole rectangle by linearity and convexity of the norm.
    inward = (-rays@unit(a.C)).min()/norm(rays).max()
    det = R_MIN**2 - r*r*(1-inward**2)
    if not (r > R_MIN and inward > 0):
        return None
    # When the corner may miss the inner sphere, the longest visible segment
    # stays outside the opaque core and is bounded by the two tangent lengths.
    horizon = det <= 0
    d_max = (np.sqrt(r*r-R_MIN**2)+np.sqrt(R_MAX**2-R_MIN**2) if horizon
             else r*inward - np.sqrt(det))
    # Normalized ray distance d = z*|Qq|. Include a margin for non-orthogonal storage.
    s_min = np.linalg.svd(a.Q, compute_uv=False).min()
    z0 = max(0., (r-R_MAX))/norm(rays).max()
    z1 = d_max/s_min
    vertices = np.vstack([a.C+z*rays for z in (z0, z1)])
    center = unit(vertices.mean(axis=0))
    angle = np.arccos(np.clip(unit(vertices)@center, -1., 1.)).max()+1.e-9
    if angle >= np.pi/2:
        return None
    # Tighter outer bound: south-polar central projection of the convex frustum.
    # A positive-denominator projective map takes its convex hull into the vertex hull.
    if (vertices[:, 2] >= 0).any():
        return None
    xy = vertices[:, :2]*R/(-vertices[:, 2:])
    ids = cv2.convexHull(xy.astype(np.float32), returnPoints=False).ravel()
    hull = xy[ids]
    eta = (-unit(vertices)[:, 2]).min()
    # Confirm all eight double-precision vertices lie inside (within 1 mm).
    if (gaps(hull, xy) > .001).any():
        raise ValueError("frustum polygon did not enclose all vertices")
    return dict(axis=center, angle_rad=float(angle), radius_km=angle*R/1000.,
                horizon=bool(horizon), polygon_m=hull, eta=eta)


def gaps(hull, points):
    """Positive distance to a separating supporting line is sufficient, not necessary."""
    hull = np.asarray(hull)
    edge = np.roll(hull, -1, axis=0)-hull
    outward = unit(np.column_stack([edge[:, 1], -edge[:, 0]]))
    return (points@outward.T - (outward*hull).sum(axis=1)).max(axis=1)


def gap_witness(a, b, gap_m):
    if a is None or b is None:
        return False
    # For p(s) = R*s.xy/(-s.z), |Dp| <= R/eta^2 along the direction chord.
    threshold = gap_m*R/(R_MIN*min(a["eta"], b["eta"])**2)+1.
    for source, target in ((a, b), (b, a)):
        hull = np.asarray(source["polygon_m"])
        edge = np.roll(hull, -1, axis=0)-hull
        axes = unit(np.column_stack([edge[:, 1], -edge[:, 0]]))
        separation = (np.asarray(target["polygon_m"])@axes.T).min(axis=0)-(hull*axes).sum(axis=1)
        if (separation > threshold).any():
            return True
    return False


def separated(pair, pool, gap_m=2000.):
    """Reject if any camera cone may overlap the existing pool of cap records."""
    if any(t is None for t in pair+pool):
        return False
    for a in pair:
        for b in pool:
            angle = np.arccos(np.clip(np.dot(a["axis"], b["axis"]), -1., 1.))
            if angle <= a["angle_rad"]+b["angle_rad"]+gap_m/R_MIN and not gap_witness(a, b, gap_m):
                return False
    return True


def inventory():
    known, reserved, dev = {}, [], {}
    for name, ids, z in archives():
        for i in ids:
            label = f"{name}/{i:05d}"
            cams = [camera(z, name, i+j) for j in (0, 1)]
            caps = [cap(a) for a in cams]
            known[label] = dict(poses=[a.identity() for a in cams], caps=caps)
            if name == "dynamic" and i in TARGETS:
                _, images, hashes = development(z, i)
                dev[label] = dict(jpeg_sha256=hashes,
                                  distinct_grays=[np.unique(img).size for img in images.reshape(-1, 512, 512)])
            reserved.extend(caps)
    if len(known) != 55 or len(dev) != 3:
        raise ValueError("unexpected exposure inventory")
    if len({k for v in known.values() for k in v["poses"]}) != 110:
        raise ValueError("repeated exposed pose")
    # Descriptive, not a claim about how many new cameras can pass this screen.
    radius = []
    for a in reserved:
        if a:
            radius.append(a["radius_km"])
    # Probe a 2 km grid in a 100 km projected disk, with no unexposed input.
    y, x = np.mgrid[-100000:100001:2000, -100000:100001:2000]
    use = np.hypot(x, y) <= 100000.
    x, y = x[use], y[use]
    directions = np.stack((x, y, -np.sqrt(R**2-x*x-y*y)), axis=1)/R
    free = np.ones(len(x), bool)
    free_polygon = free.copy()
    xy = directions[:, :2]*R/(-directions[:, 2:])
    for a in reserved:
        if a is None:
            free[:] = free_polygon[:] = False
            break
        far = directions@a["axis"] < np.cos(a["angle_rad"]+2000./R_MIN)
        free &= far
        eta = np.minimum(a["eta"], -directions[:, 2])
        free_polygon &= far | (gaps(a["polygon_m"], xy) > 2000.*R/(R_MIN*eta**2)+1.)
    return dict(exposed=known, development=dev, unknown_caps=reserved.count(None),
                probe_points=len(x), cap_only_free=int(free.sum()), probe_free=int(free_polygon.sum()),
                radius_km_limits=[min(radius), max(radius)])


if __name__ == "__main__":
    obj = inventory()
    save(CACHE / "exposed.json", obj)
    print(obj["radius_km_limits"], obj["unknown_caps"])
    for key, v in obj["development"].items():
        print(key, v["distinct_grays"])
