"""Offline evaluation. Accept only frozen surface hashes before any reference access."""
import argparse
import csv
from dataclasses import asdict
import io
import json

from inputs import CACHE, HERE, R, TARGETS, archives, camera, cv2, norm, np, ranges, save
from adapter import N, HALF, Tile
from predict import signature
from lunargs.metrics import compare_surfaces

CROP = np.s_[10:30, 10:30]


def raster(coords, vals, shape):
    """Rasterize the regular mesh with NW-SE diagonals, keeping the highest value."""
    h, w = shape
    result = np.full(shape, -np.inf)
    # Reject whole cells far from the target before generating triangles.
    xyv = np.dstack((coords, vals))
    corners = [xyv[:-1, :-1], xyv[:-1, 1:], xyv[1:, 1:], xyv[1:, :-1]]
    xy = [c[..., :2] for c in corners]
    use = (np.fmin.reduce(xy) <= [w-1, h-1]).all(axis=2) & (np.fmax.reduce(xy) >= 0).all(axis=2)
    quads = np.stack([c[use] for c in corners], axis=1)
    tri = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
    tri = tri[np.isfinite(tri).all(axis=(1, 2))]
    if not len(tri):
        return np.full(shape, np.nan)
    lo = np.maximum(0, np.ceil(tri[:, :, :2].min(axis=1)-1e-10)).astype(int)
    hi = np.minimum([w-1, h-1], np.floor(tri[:, :, :2].max(axis=1)+1e-10)).astype(int)
    x0, y0, t0 = tri[:, 0].T
    ax, ay, da = (tri[:, 1]-tri[:, 0]).T
    bx, by, db = (tri[:, 2]-tri[:, 0]).T
    det = ax*by-ay*bx
    nx, ny = (hi-lo+1).max(axis=0)
    for dx in range(nx):
        for dy in range(ny):
            u, v = (lo+[dx, dy]).T
            ok = (u <= hi[:, 0]) & (v <= hi[:, 1]) & (np.abs(det) > 1e-12)
            den = np.where(ok, det, 1.)
            a = ((u-x0)*by-(v-y0)*bx)/den
            b = (ax*(v-y0)-ay*(u-x0))/den
            ok &= (a >= -1e-10) & (b >= -1e-10) & (a+b <= 1.+1e-10)
            np.maximum.at(result, (v[ok], u[ok]), (t0+da*a+db*b)[ok])
    return np.where(np.isfinite(result), result, np.nan)


def grid_reference(a, tile, z):
    v, u = np.indices(z.shape)
    world = a.C+a.rays(np.stack([u, v], axis=-1))*z[..., None]
    local = (world-tile.origin)@tile.basis.T
    return raster(local[..., :2]/tile.g+9.5, local[..., 2], (20, 20))


def native_support(a, tile, shape):
    """Fixed native rays through the reference plane's central square, no EXR values."""
    v, u = np.indices(shape)
    rays = a.rays(np.stack([u, v], axis=-1))@tile.basis.T
    c = (a.C-tile.origin)@tile.basis.T
    z = -c[2]/np.where(np.abs(rays[..., 2]) > 1.e-12, rays[..., 2], np.nan)
    xy = c[:2] + z[..., None]*rays[..., :2]
    return (z > 0) & (np.abs(xy) < 10*tile.g).all(axis=-1)


def native_prediction(a, tile, h, shape):
    uv, z = a.project(tile.xyz(tile.grid(), h))
    inv = raster(uv, np.where(z > 0, 1./z, np.nan), shape)
    return 1./inv


def references(z, i):
    data = [z.read(ranges.member("dynamic", i+j, "exr")) for j in range(6)]
    if data != data[:2]*3 or data[0] == data[1]:
        raise ValueError("depth changes across lights")
    for b in data[:2]:
        if not b.startswith(b"v/1\x01\x02\x00\x00\x00channels\0chlist\0\x13\0\0\0Y\0\x01\0\0\0"):
            raise ValueError("unexpected EXR header")
        d = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
        if d.shape != (512, 512):
            raise ValueError("bad shape")
        yield np.where(np.isfinite(d) & (d > 0), d.astype(float), np.nan)


def checked_arrays():
    frozen = json.loads((HERE / "predictions.json").read_text(encoding="utf-8"))
    for i in TARGETS:
        entry = frozen[str(i)]
        if entry["status"] != "ready":
            raise ValueError("unavailable development key")
        with np.load(CACHE / f"pred_{i}.npz", allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        if signature(arrays) != entry["hashes"] or any(v.shape != (N, N) for v in arrays.values()):
            raise ValueError("unfrozen surface or different dimensions")
        tile = Tile(np.array(entry["origin_m"]), np.array(entry["basis"]), entry["spacing_m"],
                    np.deg2rad(entry["angles_deg"]), np.array(entry["distances_m"]))
        yield i, tile, arrays


def scores(i, side, domain, ref, methods, target):
    result = compare_surfaces(ref, methods, target=target)
    for method, score in result.methods.items():
        yield dict(key=f"{i:05d}", side=side, domain=domain, method=method,
                   target=result.n_target, reference=result.n_reference, valid=score.n_valid,
                   common=result.n_common, coverage=score.coverage, own_mae_m=score.own.mae,
                   **{k+"_m": v for k, v in asdict(score.common).items() if k != "n"})


def evaluate():
    predictions = list(checked_arrays())
    details, table = {}, []
    for name, _, z in archives():
        if name != "dynamic":
            continue
        for i, tile, full in predictions:
            local = {k: v[CROP].astype(float) for k, v in full.items()}
            xy = tile.grid(20)
            target = np.ones((20, 20), bool)

            def radial(h):
                return norm(tile.xyz(xy, h))-R

            diag = dict(saturation={k: int((np.abs(v) >= (HALF-.125)*tile.g).sum())
                                    for k, v in local.items()})
            refs = []
            for j, depth in enumerate(references(z, i)):
                a = camera(z, name, i+j)
                side = "LR"[j]
                h = grid_reference(a, tile, depth)
                refs.append(h)
                table.extend(scores(i, side, "tile", h, local, target))
                table.extend(scores(i, side, "radial", radial(h),
                                    {k: radial(v) for k, v in local.items()}, target))
                rays = native_support(a, tile, depth.shape)
                native = {k: native_prediction(a, tile, v, depth.shape)[rays] for k, v in full.items()}
                table.extend(scores(i, side, "Z", depth[rays], native, np.ones(rays.sum(), bool)))
                ok = np.isfinite(h)
                diag[side] = dict(map_valid=int(ok.sum()), outside=int((np.abs(h) > HALF*tile.g).sum()),
                                  native_rays=int(rays.sum()),
                                  map_min_m=float(h[ok].min()) if ok.any() else None,
                                  map_max_m=float(h[ok].max()) if ok.any() else None)
            delta = refs[0]-refs[1]
            ok = np.isfinite(delta)
            diag["map_both"] = int(ok.sum())
            diag["map_disagreement_mae_m"] = float(np.abs(delta[ok]).mean()) if ok.any() else None
            details[f"{i:05d}"] = diag
    return details, table


def table_text(table):
    output = io.StringIO()
    w = csv.DictWriter(output, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    for row in table:
        w.writerow({k: (format(v, ".9g") if np.isfinite(v) else "") if isinstance(v, float)
                    else v for k, v in row.items()})
    return output.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    details, table = evaluate()
    save(CACHE / "diagnostics.json", details)
    (CACHE / "scores.csv").write_text(table_text(table), encoding="utf-8", newline="\n")
    if args.verify:
        for file in ("scores.csv", "diagnostics.json"):
            if (HERE / file).read_text(encoding="utf-8") != (CACHE / file).read_text(encoding="utf-8"):
                raise ValueError("changed scores for "+file)
    print(len(table), "rows verified" if args.verify else "rows")
