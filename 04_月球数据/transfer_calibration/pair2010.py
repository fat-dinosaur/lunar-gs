"""Fixed GB-D35 development geometry. No files outside the previous data allowlist."""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"transfer_score"
sys.path.insert(0, str(PREVIOUS))
try:
    from score_source import (ORDER, PLAN as SOURCE, centres, emit, gb, grid_to_moon,
                              map_coordinates, np, sampled, sha, single_cpu, table)
    from gb_score import LOCK, correlation, open_scoring
finally:
    sys.path.pop(0)

DIGEST = "46ba69352103d37b08b042ab7c7a6a3f594ce764e063fa09e4ca556eb7e208df"
gb.guard_file(HERE/"plan.json", DIGEST)
PLAN = json.loads((HERE/"plan.json").read_bytes())
SPLIT = PLAN["split"]
MODELS = SOURCE["models"]
ROLES = {key: role for role, group in SPLIT.items() for key in group}
gb.guard_file(gb.HERE/"centres.csv", PLAN["centres_sha256"])
if LOCK != PLAN["sources_sha256"] or len(ROLES) != 35:
    raise ValueError("unexpected source or partition")
for role, direction in [("west", -1), ("buffer", 0), ("east", 1)]:
    if SPLIT[role] != [v["id"] for v in centres() if v["east_m"]*direction > 0
                       or v["east_m"] == direction == 0]:
        raise ValueError("wrong spatial split")


def run(job):
    parser = argparse.ArgumentParser(description=job.__doc__)
    parser.add_argument("--local", default="local")
    parser.add_argument("--shared", default="../../..")
    parser.add_argument("--write", action="store_true", help="default is bytewise check")
    args = parser.parse_args()
    start = time.perf_counter()
    with single_cpu() as limits, open_scoring(args.local, shared=args.shared) as s:
        print("libraries", limits, flush=True)
        files = job(s)
    for name, content in files.items():
        path = HERE/name
        data = content.encode("utf-8")
        if args.write:
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError("output mismatch "+name)
        print(name, sha(data))
    print("wall_s", round(time.perf_counter()-start, 2))


def line_pixels(s, view, uv, d):
    """Correction is added to the sampling position, not to the image."""
    if view not in (2, 3):
        raise ValueError("only the 2010 pair")
    return s._pixels(view, uv + [0., d if view == 2 else -d])


def enclose(bounds, i, uv, margin=0.):
    # Closed boxes include both neighbours of every bilinear interpolation.
    for axis, name in enumerate(("sample", "line")):
        x = uv[..., axis]
        m = margin if axis == 1 else 0.
        lo, hi = f"{name}{i}_min", f"{name}{i}_max"
        bounds[lo] = min(bounds.get(lo, np.inf), int(np.floor(x.min()-m)))
        bounds[hi] = max(bounds.get(hi, -np.inf), int(np.floor(x.max()+m))+1)


def project_nodes(s, key, n):
    pair, model = s.site(key)
    u = gb.MID + np.linspace(-24, 24, n)
    z = np.linspace(-40, 40, 2*n-1)

    def points(h, xy):
        height, row, col = np.meshgrid(h, xy, xy, indexing="ij")
        return grid_to_moon(pair, model, np.stack([col, row, height], -1))

    nodes = points(z, u)
    checks = points((z[:-1]+z[1:])/2, (u[:-1]+u[1:])/2)
    maps, errors = {}, {}
    for i in (2, 3):
        cam = s.cams[gb.PIDS[i]]

        def exact(xyz):
            return np.array([cam.project(p) for p in xyz.reshape(-1, 3)]).reshape(*xyz.shape[:-1], 2)

        values = exact(nodes)
        approx = values
        for axis in range(3):
            approx = (np.take(approx, range(1, approx.shape[axis]), axis=axis)
                      + np.take(approx, range(approx.shape[axis]-1), axis=axis))/2
        errors[f"max{i}_px"] = float(np.linalg.norm(exact(checks)-approx, axis=-1).max())
        maps[i] = values
    return maps, errors


def sweep_grid(s, key, record):
    if key not in ROLES:
        raise ValueError("development only")
    for n in (5, 9):
        nodes, errors = project_nodes(s, key, n)
        record.update(knots_xy=n, **errors)
        if max(errors.values()) <= .05:
            break
    else:
        raise gb.TileRejected("projection_budget")
    # z and xy vary independently. No affine projection of target observations.
    h, y, x = np.mgrid[0:81, 0:49, 0:49]
    index = np.stack([h/40, y/48, x/48])*(n-1)
    grid = {}
    for i, v in nodes.items():
        grid[i] = np.stack([map_coordinates(v[..., k], index, order=1, prefilter=False,
                                            mode="nearest") for k in (0, 1)], -1)
    record["line2_px"] = float(grid[2][40, 24, 24, 1])
    return grid


def windows(a):
    """Integral sums of 17 x 17 windows at stride 8, including the last window."""
    t = np.pad(a.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    v = t[:, 17::8]-t[:, :-17:8]
    return v[:, :, 17::8]-v[:, :, :-17:8]


def profile(s, grid, d):
    a, b = (line_pixels(s, i, grid[i], d) for i in (2, 3))
    sa, sb = windows(a), windows(b)
    va = windows(a*a)-sa*sa/289
    vb = windows(b*b)-sb*sb/289
    if np.any(va <= 1e-12) or np.any(vb <= 1e-12):
        raise gb.TileRejected("constant_window")
    return np.clip((windows(a*b)-sa*sb/289)/np.sqrt(va*vb), -1., 1.)


def peak(array, k):
    """Three-point parabolic increment along axis zero, zero on either edge."""
    at = lambda j: np.take_along_axis(array, j[None], axis=0)[0]
    a, b, c = at(np.maximum(k-1, 0)), at(k), at(np.minimum(k+1, len(array)-1))
    den = a-2*b+c
    ok = (k > 0) & (k < len(array)-1) & (den < 0)
    return np.divide(.5*(a-c), den, out=np.zeros_like(b), where=ok)


def match_height(s, grid, d):
    costs = profile(s, grid, d)
    k = costs.argmax(axis=0)
    return k-40+peak(costs, k), costs.max(axis=0), (k == 0) | (k == 80)


def relief(h):
    """Thirty signed differences across 9.6 m on the sheared 5 x 5 grid."""
    h = np.asarray(h, float)
    if h.shape != (5, 5) or not np.isfinite(h).all():
        raise ValueError("require finite 5x5")
    return np.concatenate([(h[:, 2:]-h[:, :-2]).ravel(), (h[2:]-h[:-2]).ravel()])


def mismatch(a, b):
    return float(np.abs(relief(a)-relief(b)).mean())
