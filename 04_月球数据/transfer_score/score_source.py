"""CPU-only source preparation. Imports only the project's development reader."""
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import single_gb  # noqa: F401
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter, uniform_filter
from scipy.stats import rankdata
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
TILES = HERE.parent/"transfer_tiles"
sys.path.insert(0, str(TILES))
try:
    import gb_cache
    import gb_context as gb
    from gb_tiles import grid_to_moon
    from freeze_gb import centres
finally:
    sys.path.pop(0)

if Path(gb.__file__).resolve().parent != TILES:
    raise ImportError("conflicting development module")
gb.guard_file(HERE/"plan.json", "944ea4f4ec67a0bc054961079536437cf93f42da964db474defaa16c3b141c87")
PLAN = json.loads((HERE/"plan.json").read_bytes())
CFG = PLAN["source"]
N, G, Z = gb.N, gb.GRID, gb.H
lo, hi, step = PLAN["grid"]["indices"]
INDEX = np.arange(lo, hi+step/2, step)
COL, ROW = np.meshgrid(INDEX, INDEX)
ORDER = [site["id"] for site in centres()]
if gb.PIDS != tuple(PLAN["pids"]) or (N, G, Z) != (64, .6, 12) or len(ORDER) != PLAN["denominator"]:
    raise ValueError("development contract mismatch")


@contextmanager
def single_cpu():
    # MKL on Windows may load OpenMP only when its thread count is first queried.
    # Discover this second pool before dispatching any array operations.
    with threadpool_limits(limits=1):
        threadpool_info()
        with threadpool_limits(limits=1):
            info = threadpool_info()
            if any(v["num_threads"] != 1 for v in info):
                raise RuntimeError("use a fresh interpreter with one BLAS/OpenMP thread")
            yield [(v["internal_api"], v["num_threads"]) for v in info]


def emit(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      indent=2, default=lambda x: x.tolist())+"\n"


def table(items):
    out = io.StringIO()
    w = csv.DictWriter(out, list(dict.fromkeys(k for r in items for k in r)), lineterminator="\n")
    w.writeheader()
    for r in items:
        w.writerow({k: round(float(v), 9) if isinstance(v, (float, np.floating)) else v for k, v in r.items()})
    return out.getvalue()


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def canonical(z):
    return sha(np.asarray(z, dtype="<f8").tobytes(order="C"))


def sampled(z):
    """Fixed 11x11 support. No nearest-fill, clipped height, or adaptive footprint."""
    a = np.asarray(z, dtype=float)
    if a.shape != (N, N):
        raise ValueError("require a 64x64 source rectified tangent-height grid in metres")
    r, c = np.floor(ROW).astype(int), np.floor(COL).astype(int)
    patch = np.stack([a[r+i, c+j] for i in (0, 1) for j in (0, 1)])
    if not np.isfinite(patch).all():
        raise gb.TileRejected("missing_prediction")
    if abs(patch).max() > Z:
        raise gb.TileRejected("outside_height_support")
    # All requested coordinates are half-integral in both axes.
    return patch.mean(axis=0)


def matcher(images, pair):
    """Plane sweep in the source rectification. Only the 44x44 interior is estimated."""
    a, b = CFG["valid_start_stop"]
    dz = CFG["height_step_m"]
    ys, xs = np.mgrid[0:N, 0:N]
    levels = np.arange(-Z, Z+dz/2, dz)
    width = CFG["zncc_width"]
    radius = width//2
    def mean(x):
        return uniform_filter(x, size=width)

    cost = []
    for z in levels:
        xyz = np.stack(((xs-gb.MID)*G, (ys-gb.MID)*G, np.full_like(xs, z, dtype=float)), -1)
        views = []
        for i in (0, 1):
            uv = pair.uv(xyz, i, N, G)
            support = uv[a-radius:b+radius, a-radius:b+radius]
            if not ((support >= 0) & (support < N-1)).all():
                raise gb.TileRejected("source_match_support")
            views.append(map_coordinates(images[i].astype(float), uv.transpose(2, 0, 1)[::-1],
                                         order=1, mode="constant", cval=0., prefilter=False))
        u, v = views
        mu, mv = mean(u), mean(v)
        cov = mean(u*v)-mu*mv
        sd = np.sqrt(np.maximum(0, mean(u*u)-mu*mu)*np.maximum(0, mean(v*v)-mv*mv))
        cost.append(np.divide(cov, sd, out=np.full_like(cov, -2.), where=sd > 1e-10)[a:b, a:b])
    scores = np.stack(cost)
    if np.any(scores.max(axis=0) < -1.5):
        raise gb.TileRejected("source_degenerate")
    k = scores.argmax(axis=0)
    raw = levels[k]
    med = median_filter(raw, size=CFG["median_width"], mode="reflect")
    smooth = gaussian_filter(med, sigma=CFG["gaussian_sigma"], mode="reflect")
    x, y = (xs[a:b, a:b]-gb.MID)*G, (ys[a:b, a:b]-gb.MID)*G
    design = np.stack((np.ones_like(x), x, y), -1).reshape(-1, 3)
    weights = np.ones(raw.size)
    for _ in range(CFG["huber_iterations"]):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(design*root[:, None], med.ravel()*root, rcond=None)[0]
        resid = abs(design@beta-med.ravel())
        weights = CFG["huber_m"]/np.maximum(resid, CFG["huber_m"])
    fitted = (design@beta).reshape(x.shape)
    def embed(inner):
        field = np.full((N, N), np.nan)
        field[a:b, a:b] = inner
        return field
    return embed(smooth), embed(fitted), dict(huber_intercept_m=beta[0], dx=beta[1], dy=beta[2],
        slope_deg=np.degrees(np.arctan(np.linalg.norm(beta[1:]))),
        boundary_fraction=np.mean(abs(raw)==Z), median_peak_ncc=np.median(scores.max(axis=0)),
        nmad_m=1.4826*np.median(abs(raw-np.median(raw))))


def surfaces(images, pair):
    robust, slope, info = matcher(images, pair)
    flat = np.zeros((N, N), dtype=float)
    ramp = PLAN["slope_perturbation"]*(np.indices(flat.shape)[1]-gb.MID)*G
    fields = dict(flat=flat, stereo=robust, slope=slope, inverted=-robust, down8=flat-8,
                  down4=flat-4, up4=flat+4, up8=flat+8, tilt_minus=-ramp, tilt_plus=ramp)
    if list(fields) != PLAN["models"]:
        raise ValueError("unexpected models")
    return fields, info


def primary_reader(local, shared):
    """Check the 2011-only hash recorded before the earlier diagnostic pass."""
    return gb_cache.open_saved(local, shared=shared)


def freeze(reader):
    records, source = {}, {}
    if reader.img:
        raise ValueError("start from an unused development reader")
    payload = json.dumps(gb_cache._primary(reader.records), sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":"))+"\n"
    if sha(payload.encode()) != PLAN["primary_sha256"]:
        raise ValueError("wrong primary snapshot")
    for site in centres():
        key = site["id"]
        try:
            pair, im, model, diag = reader.read(site["lon_deg"], site["lat_deg"])
            fields, info = surfaces(im, pair)
        except gb.TileRejected as exc:
            records[key] = dict(source_status=exc.code)
            continue
        records[key] = dict(source_status="ok", coarse_height_m=model["height_m"], **info,
                            sha256={k: canonical(z) for k, z in fields.items()})
        source[key] = fields
    if set(reader.img) != set(gb.PRIMARY):
        raise RuntimeError("incorrect input views")
    return records, source
