"""R260. Read E054 frozen fields, with no author modules or scan inputs."""
import os

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "1"

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "06_实验与结果/records"
LOCK = "ed166dfcd0afc2ffd7acf48f95e6b58c5f773402db0643a0cc85c35cdad9d37c"
KEYS = [f"{letter}_{light}" for letter in "ABC" for light in (30, 270)]
TOPS = (80, 272, 464, 656, 848, 1040)
TOL = 1e-7


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def checked(path, expected):
    with path.open("rb") as src:
        require(file_digest(src, "sha256").hexdigest() == expected, path.name)
    return path


def kernels():
    # Match effective sample count in the finite square using principal axes.
    grid = np.array([(x, y) for x in range(-3, 4) for y in range(-3, 4)])

    def size(cov):
        radius = np.linalg.solve(np.linalg.cholesky(cov), grid.T)
        val = np.exp(-0.5 * (radius**2).sum(axis=0))
        prob = val / val.sum()
        return 1 / (prob @ prob)

    covs = [np.eye(2) * 1.8**2]
    goal = size(covs[0])
    for axis in ((1, 0), (1, 1), (0, 1), (-1, 1)):
        form = np.eye(2) + (2.5**2 - 1) * np.outer(axis, axis) / np.dot(axis, axis)
        lo, hi = 0., 10.
        for _ in range(64):
            mid = (hi + lo) / 2
            if size(form * mid**2) < goal:
                lo = mid
            else:
                hi = mid
        covs.append(form * mid**2)
    return np.stack(covs)


def sample(mask, rows, cols, move, shape):
    pad = np.pad(mask.astype(np.int8), 1)
    count = np.lib.stride_tricks.sliding_window_view(pad, (3, 3)).sum(axis=(-1, -2))
    size = count[rows, cols]
    groups = dict(all=np.ones(len(size), bool), full=size == 9, holes=size < 9,
                  top=rows == rows.min(), bottom=rows == rows.max(),
                  plus=move > .8, minus=move < -.8, within=abs(move) <= .8)
    for i in range(5):
        groups[f"shape{i}"] = shape == i
    chosen = [move.argmin(), move.argmax(), abs(abs(move) - .8).argmin()]
    for group in groups.values():
        indices = np.flatnonzero(group)
        if len(indices):
            chosen.extend(indices[np.linspace(0, len(indices)-1, min(16, len(indices)), dtype=int)])
    take = np.unique(chosen)
    return take, size[take], {k: int(g[take].sum()) for k, g in groups.items()}


def symmetric(values):
    a = np.empty((len(values), 3, 3))
    i, j = np.triu_indices(3)
    a[:, i, j] = a[:, j, i] = values
    return a


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def norm(a):
    return np.linalg.norm(a.reshape(len(a), -1), axis=1)


def audit_block(run, block, cam, valid, initial, covs):
    y0 = block["y"]
    tag = f"{block['key']}_{y0}"
    require(cam == block["cam"], "calibration")
    stripe = slice(y0, y0 + 96)
    raw = initial[stripe]
    active = valid[stripe] & np.isfinite(raw)
    require(active.sum() == block["n"], "active")
    index = np.full(active.shape, -1, dtype=int)
    index[active] = np.arange(active.sum())
    rows, cols = np.nonzero(active[16:80])
    rows += 16
    base = raw[rows, cols]
    require(len(base) == block["queries"] and len(base), "query")
    with np.load(checked(run / (tag + "_out.npz"), block["output"])) as f:
        require(np.array_equal(f["raw"], base), "raw")
        s, limit, linear = f["AS"], f["AL"], f["ASe"]
    for values in (base, s, limit, linear):
        require(np.isfinite(values) & (values > 0), "output domain")
    clipped = np.minimum(base + .8, np.maximum(s, base - .8))
    require(np.array_equal(limit, clipped), "AL exact clip")
    move = s - base
    full = dict(queries=len(base), changed=int((s != limit).sum()),
                strict=int((abs(move) > .8).sum()), beyond=int((abs(move) > .80000001).sum()),
                approx_over_tol=int((abs(s - linear) > TOL).sum()),
                approx_gate_flips=int(((abs(move) > .80000001) !=
                                       (abs(linear - base) > .80000001)).sum()))
    with np.load(checked(run / (tag + ".npz"), block["fields"])) as f:
        require(np.array_equal(f["active"], active), "active map")
        fit = f["fit"][:, 1, :].copy()
        centers, normals, packed = f["mean"], f["normal"], f["cov"]
    query, counts, groups = sample(active, rows, cols, move, fit[index[rows, cols], 5])
    # Explicit pixel lookup. A missing center cannot contribute even on the boundary.
    edges = []
    for i, j in enumerate(query):
        for r in range(max(0, rows[j]-1), min(rows[j]+2, active.shape[0])):
            for c in range(max(0, cols[j]-1), min(cols[j]+2, active.shape[1])):
                if active[r, c]:
                    edges.append((i, r, c, index[r, c]))
    dest, r, c, src = np.array(edges).T
    require(np.array_equal(np.bincount(dest), counts), "neighbor counts")
    qxy = np.column_stack((cols[query], rows[query] + y0))
    xy = np.column_stack((c, r + y0))
    delta = qxy[dest] - xy
    self_edge = (delta == 0).all(axis=1)
    require(np.array_equal(dest[self_edge], np.arange(len(query))), "self")
    errors = {}

    def test(name, value, coords=xy):
        err = np.abs(value)
        bad = np.flatnonzero(~np.isfinite(err) | (err > TOL))
        if len(bad):
            i = bad[0]
            raise ArithmeticError((tag, name, coords[i].tolist(), float(err[i])))
        errors[name] = float(np.max(err))

    fx, fy, cx, cy, b = (cam[k] for k in ("fx", "fy", "cx", "cy", "baseline"))
    fb = fx * b
    focal = np.array([fx, fy])
    principal = np.array([cx, cy])

    def ray(uv):
        return np.column_stack(((uv - principal) / focal, np.ones(len(uv))))

    def stereo(point, pixels, disparity):
        left = point[:, :2] / point[:, 2:] * focal + principal
        right = (point[:, 0] - b) / point[:, 2] * fx + cx
        return np.maximum(norm(left - pixels), abs(right - pixels[:, 0] + disparity))

    # A triangle from three independently back-projected disparity samples.
    f = fit[src]
    d = raw[r, c] + f[:, 7]
    slopes = f[:, 1:3] * f[:, 6:7] / 3
    require((d > 0) & (d[:, None] + slopes > 0).all(axis=1), "triangle depths")
    anchor = ray(xy) * (fb / d[:, None])
    chords = []
    for k, step in enumerate(np.eye(2)):
        tip = ray(xy + step) * (fb / (d + slopes[:, k])[:, None])
        chords.append(tip - anchor)
    n = np.cross(*chords)
    require(norm(n) > 0, "degenerate")
    n /= norm(n)[:, None]
    center, normal, cov = centers[src], normals[src], symmetric(packed[src])
    test("center_m", norm(anchor - center))
    test("center_stereo_px", stereo(center, xy, d))
    test("normal", norm(n - normal))
    require((dot(normal, center) > 0) & (center[:, 2] > 0), "normal orientation")
    for k, chord in enumerate(chords):
        test(f"orthogonal{k}", dot(normal, chord) / norm(chord))
    # Differential lift from secants, then project the stored covariance.
    tangent = np.stack(chords, axis=2) * (1 + slopes / d[:, None])[:, None, :]
    shape = f[:, 5].astype(int)
    require((shape >= 0) & (shape < 5) & (shape == f[:, 5]), "shape")
    C = covs[shape]
    lift = tangent @ C @ tangent.transpose(0, 2, 1)
    test("cov3_relative", norm(lift - cov) / norm(lift))
    projection = np.zeros((len(src), 2, 3))
    projection[:, :, :2] = np.diag(focal)
    projection[:, :, 2] = principal - xy
    projection /= center[:, 2, None, None]
    test("cov2_relative", norm(projection @ cov @ projection.transpose(0, 2, 1) - C) / norm(C))
    test("cov_normal", norm(cov @ normal[:, :, None]) / norm(cov))

    # Use the actual stored plane and its two nonzero principal axes.
    line = ray(qxy[dest])
    require(dot(line, normal) > 0, "forward ray")
    z = dot(center, normal) / dot(line, normal)
    hit = line * z[:, None]
    disp = fb / z
    affine = d + dot(slopes, delta)
    require((disp > 0) & (affine > 0), "intersection depths")
    test("intersection_stereo_px", stereo(hit, qxy[dest], affine))
    test("intersection_px", disp - affine)
    eigen, basis = np.linalg.eigh(cov)
    require(eigen[:, 1] > 0, "rank below two")
    test("zero_eigen_relative", eigen[:, 0] / eigen[:, 1])
    coords = np.einsum("ni,nij->nj", hit - center, basis)
    test("null_displacement_m", coords[:, 0])
    radius = (coords[:, 1:]**2 / eigen[:, 1:]).sum(axis=1)
    radius2 = dot(delta, (np.linalg.inv(C) @ delta[:, :, None])[:, :, 0])
    exact = radius2 * (d / affine)**2
    test("radius_squared", radius - exact)
    phi = np.column_stack((np.ones(len(src)), delta / 3))
    sensitivity = dot(phi, (symmetric(f[:, 8:14]) @ phi[:, :, None])[:, :, 0])
    require(sensitivity >= -1.e-5, "response")
    divisor = .01 + np.maximum(sensitivity, 0.)

    def blend(values, rad):
        wt = np.exp(-rad / 2) / divisor
        require(np.isfinite(wt) & (wt > 0), "weights")
        return np.bincount(dest, wt * values) / np.bincount(dest, wt)

    result = blend(disp, radius)
    test("AS_px", result - s[query], qxy)
    restricted = base[query] + np.clip(result - base[query], -.8, .8)
    test("AL_px", restricted - limit[query], qxy)
    test("exact2D_px", blend(affine, exact) - s[query], qxy)
    test("ASe_px", blend(affine, radius2) - linear[query], qxy)
    # Diagnostics, not accuracy claims. Compare pre-scan readouts only.
    diff = abs(s - linear)
    # Additional diagnostic after the first pass. Separate inherited disparity
    # differences between grid cells and each plane's local displacement.
    inherited = blend(raw[r, c], radius) - base[query]
    local = blend(disp - raw[r, c], radius)
    test("decomposition_px", inherited + local - move[query], qxy)
    extreme = np.argmax(abs(move[query]))
    wt = np.exp(-radius / 2) / divisor
    witness = dict(tag=tag, move_px=float(move[query][extreme]),
                   inherited_px=float(inherited[extreme]), local_px=float(local[extreme]),
                   own_share=float(wt[self_edge][extreme] / wt[dest == extreme].sum()),
                   neighbors=int(counts[extreme] - 1))
    diagnostics = dict(max_approx_px=float(diff.max()),
                       max_approx_depth_mm=float((abs(fb / s - fb / linear) * 1000).max()),
                       max_abs_move_px=float(abs(move).max()),
                       max_radius_gap=float(abs(radius2 - radius).max()),
                       max_factor_delta=float(abs((d / affine)**2 - 1).max()),
                       max_abs_local_move_px=float(abs(disp - raw[r, c]).max()))
    extras = dict(edges=len(src), halo=int(np.sum((r < 16) | (r >= 80))),
                  partial_fit=int((f[:, 15] < 49).sum()), negative_var=int((sensitivity < 0).sum()),
                  x_edge=int(((qxy[:, 0] == 0) | (qxy[:, 0] == active.shape[1]-1)).sum()))
    groups.update(extras)
    return dict(tag=tag, domain=full, sampled=groups, max_error=errors, diagnostic=diagnostics,
                witness=witness)


def combine(rows):
    combined = {}
    for key in ("domain", "sampled", "max_error", "diagnostic"):
        combined[key] = {k: (sum if key in ("domain", "sampled") else max)
                         (r[key][k] for r in rows) for k in rows[0][key]}
    combined["max_move_example"] = max((r["witness"] for r in rows), key=lambda w: abs(w["move_px"]))
    return combined


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    lock = checked(RECORD / "E054/predictions.json", LOCK)
    checked(args.run / "predictions.json", LOCK)
    spec = json.loads(lock.read_text(encoding="utf8"))
    meta = spec["settings"]
    require(meta["arms"] == ["I", "A", "B"], "fit ordering")
    require(meta["fields"][:16] == "t s h loss neff shape shrink t_shrunk v00 v01 v02 v11 v12 v22 code n".split(),
            "field order")
    covs = kernels()
    bank_error = float(abs(np.linalg.inv(covs) - meta["precision"]).max())
    require(bank_error <= TOL, "kernel precision")
    path = RECORD / "E044/predictions.json"
    checked(path, meta["code"][path.relative_to(ROOT).as_posix()])
    sources = json.loads(path.read_text(encoding="utf8"))["views"]
    pairs, blocks = {}, []
    for key in KEYS:
        files = sources[key]
        photo = checked(args.inputs / "inputs" / (key + ".npz"), files["input_sha256"])
        disp = checked(args.inputs / "predictions" / (key + ".npz"), files["sgbm_sha256"])
        with np.load(photo) as f:
            K = f["K"]
            cam = dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], baseline=float(f["baseline_m"]))
            valid = f["valid_left"].astype(bool)
        with np.load(disp) as f:
            initial = f["disparity_px"].astype(float)
        for top in TOPS:
            tag = f"{key}_{top}"
            block = spec["blocks"][tag]
            require((block["y"], block["key"]) == (top, key), "tag")
            blocks.append(audit_block(args.run, block, cam, valid, initial, covs))
        pairs[key] = combine(blocks[-len(TOPS):])
        print(key, pairs[key]["domain"], pairs[key]["sampled"]["all"], flush=True)
        del initial, valid
    require(len(blocks) == len(spec["blocks"]), "blocks")
    report = dict(lock=LOCK, tolerance=TOL, kernel_precision_max_error=bank_error,
                  overall=combine(blocks), pairs=pairs,
                  coverage={r["tag"]: [r["sampled"][k] for k in ("all", "holes", "plus", "minus")]
                            for r in blocks})
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(report, out, sort_keys=True, indent=1, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
