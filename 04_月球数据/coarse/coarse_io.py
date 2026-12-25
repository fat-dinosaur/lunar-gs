"""A11-H1 policy, native read bounds and CDR slicing. Input paths are explicit."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from coarse_match import P, R, START, LOW, HIGH, Reject

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORRECTION = json.loads((HERE/"correction.json").read_text(encoding="utf-8"))
LINE_BIAS = CORRECTION["observed_minus_predicted_line_px"]
DIRS = [HERE.parent/"orbit", HERE.parent/"imagery", ROOT/"01_基础知识", ROOT/"05_算法代码/src"]
sys.path[:0] = list(map(str, DIRS))
try:
    import pushbroom as pb
    import nac
    import fetch_nac
    from affine_a11 import build
    from lunargs import rectify
finally:
    del sys.path[:len(DIRS)]
for mod, folder in ((pb, DIRS[0]), (nac, DIRS[1]), (fetch_nac, DIRS[1]),
                    (build, DIRS[2]/"affine_a11"), (rectify, DIRS[3]/"lunargs")):
    if Path(mod.__file__).resolve().parent != folder:
        raise ImportError("wrong module "+mod.__name__)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    files = [HERE/f for f in ("a11_coarse.py", "coarse_match.py", "coarse_io.py", "plan.json", "correction.json")]
    files += [DIRS[0]/f for f in ("pushbroom.py", "scenes.csv", "kernels.csv")]
    files += [DIRS[1]/"nac.py", DIRS[1]/"fetch_nac.py",
              DIRS[2]/"affine_a11/build.py", DIRS[3]/"lunargs/rectify.py"]
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files}


def bundle_sha256():
    return sha(json.dumps(sources(), sort_keys=True).encode())


def policy(policy_root, role, seal, seal_sha256):
    protocol, split, mask = (Path(policy_root)/k for k in P["policy_sha256"])
    for path, expected in zip((protocol, split, mask), P["policy_sha256"].values(), strict=True):
        if sha(path.read_bytes()) != expected:
            raise RuntimeError("changed isolation rules: "+path.name)
    cfg = json.loads(split.read_text(encoding="utf-8"))
    if (cfg["id"] != "A11-H1" or cfg["planning_height_m"] != START
            or cfg["planning_bounds_m"] != [LOW, HIGH] or pb.R0 != R
            or cfg["image_halo_px"] != P["native_halo_px"]):
        raise RuntimeError("incompatible geometry")
    if role not in ("fit", "west_lalt", "south_lola"):
        raise ValueError("unsupported split")
    jobs = None
    if role != "fit":
        if not seal or not seal_sha256:
            raise PermissionError("requires a separately frozen, single-role forward job")
        data = Path(seal).read_bytes()
        if sha(data) != seal_sha256:
            raise PermissionError("job digest mismatch")
        job = json.loads(data)
        if (set(job) != {"role", "bundle_sha256", "blocks"} or job["role"] != role
                or job["bundle_sha256"] != bundle_sha256() or not job["blocks"]):
            raise PermissionError("job or version mismatch")
        jobs = [tuple(x) for x in job["blocks"]]
    elif seal is not None or seal_sha256 is not None:
        raise ValueError("do not mix development and sealed jobs")
    guard = {"fit": P["fit_guard_m"], "west_lalt": cfg["guard_m"]["LALT"],
             "south_lola": cfg["guard_m"]["LOLA"]}[role]
    return cfg[role], guard, jobs


def contain(bounds, xyz, guard, reason):
    """Require full geographical box plus spherical positioning allowance."""
    x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
    lon = np.degrees(np.arctan2(y, x)) % 360
    lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    a = guard/(R+LOW)
    if not (0 <= a < .1 and np.isfinite(lon).all() and np.max(np.abs(lat)) < 10):
        raise Reject(reason)
    dy = math.degrees(a)
    dx = math.degrees(math.asin(math.sin(a)/math.cos(math.radians(np.abs(lat).max()))))
    box = [float(lon.min()-dx), float(lon.max()+dx), float(lat.min()-dy), float(lat.max()+dy)]
    if not (bounds[0] < box[0] <= box[1] < bounds[1] and bounds[2] < box[2] <= box[3] < bounds[3]):
        raise Reject(reason, box=box)
    return box


def direction(axes, east, south):
    u = axes @ [east, south, R+START]
    return u/np.linalg.norm(u)


def planning_points(axes, side, bounds, guard):
    h = side/2+P["padding_m"]
    rays = np.stack([direction(axes, e, s) for e in (-h, 0., h) for s in (-h, 0., h)])
    contain(bounds, rays, guard, "block_split")
    return np.vstack([(R+z)*rays for z in (START, LOW, HIGH)])


def plan_view(cam, points, bounds, guard, line_bias=0):
    # Reject the entire pair if either view cannot enclose the altitude sweep.
    uv = np.array([cam.project(p) for p in points])
    margin = P["native_halo_px"]
    left, top = (np.floor(uv.min(axis=0)).astype(int)-margin).tolist()
    right, bottom = (np.ceil(uv.max(axis=0)).astype(int)+margin+1).tolist()
    if type(line_bias) is not int:
        raise RuntimeError("only integral row shifts are supported")
    # The raw rectangle is indexed in observed CDR coordinates. Require
    # support under both the nominal and the corrected interpretation.
    rect = [left, top+line_bias, right, bottom+line_bias]
    start, end = min(top, rect[1]), max(bottom, rect[3])
    if left < cam.span[0] or start < 0 or right > cam.span[1] or end > cam.nl:
        raise Reject("science_frame", pid=cam.pid, rect=rect)
    lines = np.arange(start-.5, end, .5)
    lines[-1] = np.nextafter(lines[-1], -np.inf)
    pos, rot = (np.stack(x) for x in zip(*(cam.pose(line) for line in lines)))
    # Every native row and row edge, five detector positions. Rays follow
    # NAC.ray's signed detector pitch. Check near intercepts for BOTH radii.
    sample = np.linspace(left-.5, np.nextafter(right-.5, -np.inf), 5)
    yd = cam.pitch*(sample+1-cam.bore)
    yu = yd/(1+cam.k*yd**2)
    d = (rot[:, None, :, 1]*yu[:, None]+rot[:, None, :, 2]*cam.f)/np.hypot(yu, cam.f)[:, None]
    c = pos[:, None, :]
    b = np.sum(c*d, axis=-1)
    endpoints = []
    for h in (LOW, HIGH):
        disc = b*b-np.sum(c*c, axis=-1)+(R+h)**2
        if not (np.all(disc >= 0) and np.all(b < 0) and np.all(np.sum(c*c, axis=-1) > (R+h)**2)):
            raise Reject("ray_intercept", pid=cam.pid)
        endpoints.append(c+(-b-np.sqrt(disc))[..., None]*d)
    # Extra metre beyond the policy guard for sub-row and cross-track sampling.
    box = contain(bounds, endpoints, guard+1., "window_split")
    # Nominal row l gives the pose for observed row l + line_bias.
    rows = slice(1+2*(top-start), 1+2*(bottom-start), 2)
    return dict(cam=cam, rect=rect, box=box, line_bias=line_bias,
                poses=(pos[rows], rot[rows]), dn_width=right-left)


def load_view(folder, view):
    """Exactly one screened little-endian rectangle. Never hash the whole IMG."""
    pid = view["cam"].pid
    info = pb.SCENES[pid]
    path, label = folder/(pid+".IMG"), folder/(pid+".lbl")
    size = int(info["label_bytes"])
    left, top, right, bottom = view["rect"]
    with path.open("rb", buffering=0) as f:
        head = f.read(size)
        if (sha(head) != info["label_sha256"] or label.stat().st_size != size
                or label.read_bytes() != head):
            raise RuntimeError("CDR label mismatch "+pid)
        meta = nac.label(label)
        offset, (nl, ns) = nac.layout(meta)
        if (path.stat().st_size != offset+2*ns*nl or meta["PRODUCT_ID"] != pid
                or (ns, nl) != (view["cam"].ns, view["cam"].nl)):
            raise RuntimeError("CDR layout mismatch "+pid)
        data = bytearray()
        for row in range(top, bottom):
            f.seek(offset+2*(row*ns+left))
            part = f.read(2*(right-left))
            if len(part) != 2*(right-left):
                raise OSError("short CDR row")
            data.extend(part)
    dn = np.frombuffer(data, dtype="<i2").reshape(bottom-top, right-left)
    io = nac.to_iof(dn, meta)
    if not np.isfinite(io).all():
        raise Reject("invalid_dn", pid=pid)
    view.update(iof=io, sha256=sha(data), layers=[gaussian_filter(io, s) for _, _, s in P["levels"]])


@contextmanager
def cameras(local):
    cache = Path(local).resolve()/"orbit"
    build.inventory(pb, cache)
    with pb.camera_set(cache=cache, solution="grail") as cams:
        yield cams
