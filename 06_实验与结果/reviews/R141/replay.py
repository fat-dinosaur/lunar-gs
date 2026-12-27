"""R141. Offline E029 B simulation replay, independent common readout, no optimiser search."""
import argparse
import csv
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[3]
ARC = ROOT / "06_实验与结果/records/E029"
R = 1737400.
NAMES = "zero corr height_geom height splat_geom splat transport ray_light negative shift".split()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def image_digest(a):
    return sha256(np.asarray(a, dtype="<f8").tobytes(order="C")).hexdigest()


def tables():
    out = []
    for phase in ("A", "B"):
        with (ARC/(phase+".csv")).open(encoding="utf8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("variant", "base") == "base"]
        def identity(r):
            return (int(r["group"]), r["law"], int(r["rotate"]), float(r["noise"]),
                    r["world"], r["method"], int(r.get("b_turn", -1)))
        data = {identity(r): r for r in rows}
        check(len(rows) == len(data) == (1536 if phase == "A" else 3840), "keys")
        out.append(data)
    return out


def rot(v, angle):
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    x, y, z = v
    return np.array([c*x-s*y, s*x+c*y, z])


def optics(pair, deg):
    """Use only the independent camera ray interface. Select B at radius 12 directly."""
    from repeat_projection import rays
    site = json.loads((ROOT/"04_月球数据/repeat_geometry/sources.json").read_text(encoding="utf8"))
    lon, lat = np.radians(site["sites"]["primary"]["center"])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    north = np.cross(up, east)
    # Positive EN rotation of the ray, with no rotation of the coordinate grid.
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    en = np.column_stack([c*east-s*north, s*east+c*north])
    row, col = np.indices((96, 96))
    r2 = (row-48)**2+(col-48)**2
    use = (r2 <= 144 if pair.epoch == "B" else
           ((row >= 28) & (row < 68) & (col >= 28) & (col < 68)))
    rr, cc = row[use], col[use]
    if pair.epoch == "B":
        check(len(rr) == 441 and (r2[use] <= 36).sum() == 113, "region count")
    else:
        check(len(rr) == 1600, "crop count")
    # Deliberately use a different subpixel ordering from the fitting implementation.
    offsets = np.array(list(itertools.product([.25, -.25], repeat=2)))
    pieces = []
    for v in pair.views:
        check(v.rotation_deg == deg, "view angle")
        ray = rays(v.camera, v.sample0 + cc[:, None] + offsets[:, 0],
                   v.line0 + rr[:, None] + offsets[:, 1])
        check(ray.valid.all(), "ray")
        C, D = ray.origin, ray.direction
        dot = lambda u, v: np.sum(u*v, axis=-1)
        a, b = dot(D, D), dot(C, D)
        h = np.sqrt(b*b-a*(dot(C, C)-R**2))
        p = C + ((-b-h)/a)[..., None]*D
        pieces.append((p@en, D@en, h, a))
    return use, np.tile(r2[use] <= 36, 2), tuple(pieces)


def light_data(pair):
    return [(v.sun, v.view) for v in pair.views]


def matrix(beams, lights, law, shape, depth, shift):
    """Physical rays, independent shell fixed point, analytic slopes and 4 bilinear nodes."""
    centers = np.array([shape.cx + (shape.w if shift else 0.), shape.cy])
    parts = []
    for (p, d, h, a), (sun, view) in zip(beams, lights, strict=True):
        xy = p
        for _ in range(18):
            off = xy - centers
            z = -depth*np.exp(-.5*np.sum(off*off, axis=-1)/shape.w**2)
            delta = z*(2*R+z)
            dt = -delta/(h+np.sqrt(h*h+a*delta))
            new = (p+dt[..., None]*d)*(R/(R+z))[..., None]
            if np.max(abs(new-xy)) < 2e-11:
                xy = new
                break
            xy = new
        else:
            raise ValueError("intersection closure")
        off = xy - centers
        slope = (-z/shape.w**2)[..., None]*off
        cos_i = sun[2]-slope@sun[:2]
        cos_e = view[2]-slope@view[:2]
        light = (cos_i/np.sqrt(1+np.sum(slope**2, axis=-1)) if law == "lambert"
                 else cos_i/(cos_i+cos_e))
        check(np.min(light) > 0, "light")
        ij = np.floor(xy).astype(int)
        check(ij.min() >= -20 and ij.max() < 20, "off support")
        rows = np.arange(len(p))[:, None]
        part = sparse.csr_matrix((len(p), 1681))
        for ex, ny in itertools.product((0, 1), repeat=2):
            idx = ij + (ex, ny)
            cols = (idx[..., 1]+20)*41+idx[..., 0]+20
            weight = np.prod(1-abs(xy-idx), axis=-1)*light/4
            part += sparse.csr_matrix((weight.ravel(), (np.broadcast_to(rows, cols.shape).ravel(),
                                                      cols.ravel())), shape=part.shape)
        parts.append(part)
    return sparse.vstack(parts, format="csr")


line = sparse.diags([[-1.]*40, [1.]*40], [0, 1], shape=(40, 41))
lap = sparse.kronsum(line.T@line, line.T@line, format="csc")


def invert(A, pixels):
    # Other sparse ordering and assembly than pit_inverse.fit.
    system = A.T@A + .001*lap
    rhs = A.T@pixels
    x = spsolve(system, rhs, permc_spec="COLAMD", use_umfpack=False)
    check(np.max(abs(system@x-rhs)) < 2e-10, "normal residual")
    sse = np.sum((pixels-A@x)**2)
    objective = sse + .001*sum(np.sum(np.diff(x.reshape(41, 41), axis=i)**2) for i in (0, 1))
    return x, A.max(axis=0).toarray().ravel() > 0, sse, objective


def positions(pair):
    """Correlation diagnostic only. It never substitutes for the archived depth."""
    out = []
    sh = pair.shape
    x, y = np.mgrid[-10.:10.:41j, -10.:10.:41j]
    r2 = (x-sh.cx)**2+(y-sh.cy)**2
    for v in pair.views:
        depth = np.arange(-8, 25)[:, None, None]/8
        col, row, ok = v.local(x, y, -depth*np.exp(-.5*r2/sh.w**2))
        check(ok.all() and min(row.min(), col.min()) >= 28 and max(row.max(), col.max()) <= 67,
              "spline support")
        out.append(np.stack((row-28, col-28)))
    return out


def corr(pos, pair):
    vals = []
    for xy, v in zip(pos, pair.views, strict=True):
        v1 = ndimage.map_coordinates(v.image[28:68, 28:68], xy, order=3).reshape(33, -1)
        v1 -= v1.mean(axis=1, keepdims=True)
        vals.append(v1/np.linalg.norm(v1, axis=1, keepdims=True))
    loss = 1-np.sum(vals[0]*vals[1], axis=1)
    i = np.argmin(loss)
    delta = 0.
    if 0 < i < 32:
        a, b, c = loss[i-1:i+2]
        delta = np.clip((a-c)/(2*(a+c-2*b)), -.5, .5)
    return (i-8+delta)/8


def run(short):
    from pit_forward import simulate_a, simulate_b
    A, B = tables()
    nr, seen, matches = 0, set(), 0
    err = dict(sse=0., objective=0., mse=0., inside=0., outside=0., noise=0., crop=0.)
    def compare(k, x, ref, tol):
        e = abs(float(x)-float(ref))
        err[k] = max(err[k], e)
        check(e <= tol, (k, x, ref, e))

    geom = {}
    recalculated = {}
    for g in range(1 if short else 8):
        A_cache = {}
        fitted = {}
        for law, turn, sigma, w in itertools.product(["lambert"] if short else ["lambert", "ls"],
                [0] if short else [0, 1], [0.] if short else [0., .002], "PMF"):
            key = (g, law, turn, sigma, w)
            p = simulate_a(g, w, law=law, rotate=bool(turn), noise=sigma)
            if "A" not in geom:
                geom["A"] = optics(p, 0)
            if not A_cache:
                pos = positions(p)
            A_cache[law, turn, sigma, w] = p
            sig = image_digest(p.images)
            check({A[key+(m, -1)]["image_sha"] for m in NAMES[:8]} == {sig}, "A identity")
            if turn:
                ref = A_cache[law, 0, sigma, w]
                for j, v in enumerate(p.views):
                    check(np.allclose(v.sun, rot(ref.views[j].sun, 85*j), rtol=0, atol=1e-14)
                          and np.array_equal(v.view, ref.views[j].view), "A rotation")
            if sigma:
                old = A_cache[law, turn, 0., w]
                noise_check(g, p.images-old.images, sigma, 3, compare)
            mask, _, beams = geom["A"]
            data = p.images[:, mask].ravel()
            for method in NAMES:
                source = method if method in NAMES[:8] else "transport"
                d = float(A[key+(source, -1)]["depth"])*(-1 if method == "negative" else 1)
                mat = matrix(beams, light_data(p), law, p.shape, d, method == "shift")
                coef, active, sse, objective = invert(mat, data)
                fitted[key+(method,)] = (p.shape, d, coef, active, sse, objective,
                                          corr(pos, p) if method == "corr" else None)

        # No B observations or B scores used in the fitting stage.
        B_cache = {}
        for case, (shape, d, x, active, sse, objective, crop) in fitted.items():
            _, law, turn, sigma, w, method = case
            for bturn in (0, 1):
                ident = law, bturn, sigma, w
                key = case+(bturn,)
                rec = B[key]
                if ident not in B_cache:
                    b = simulate_b(g, w, law=law, rotate=bool(bturn), noise=sigma)
                    B_cache[ident] = b
                    if bturn not in geom:
                        geom[bturn] = optics(b, bturn*42)
                    if bturn:
                        ref = B_cache[law, 0, sigma, w]
                        for v, v0 in zip(b.views, ref.views, strict=True):
                            check(np.allclose(v.view, rot(v0.view, 42), atol=1e-14, rtol=0)
                                  and np.array_equal(v.sun, v0.sun), "B rotation")
                    if sigma:
                        old = B_cache[law, bturn, 0., w]
                        noise_check(g, b.images-old.images, sigma, 5, compare)
                b = B_cache[ident]
                check(image_digest(b.images) == rec["b_img_sha"], "B identity")
                seen.add((g, *ident))
                mask, inner, beams = geom[bturn]
                H = matrix(beams, light_data(b), law, shape, d, method == "shift")
                unseen = H[:, ~active].sum(axis=1).A1
                check(not np.any(unseen) and int(rec["unsupported"]) == 0 and
                      float(rec["max_share"]) == 0., "unsupported")
                check(active.sum() == int(rec["a_active"]) and
                      np.sum(active & ((x<0) | (x>1))) == int(rec["a_out"]), "A support")
                compare("sse", sse, rec["a_sse"], 1e-9)
                compare("objective", objective, rec["a_objective"], 1e-9)
                if crop is not None:
                    compare("crop", crop, rec["corr_crop"], 1e-8)
                pred = H@x
                matches += int(image_digest(pred) == rec["b_pred_sha"])
                loss = (pred-b.images[:, mask].ravel())**2
                recalculated[key] = np.array([loss.mean(), loss[inner].mean(), loss[~inner].mean()])
                for region, value in zip(("mse", "inside", "outside"), recalculated[key], strict=True):
                    compare(region, value, rec[region], 1e-12)
                nr += 1
        print("group", g, "cumulative rows", nr, flush=True)

    signs = lambda x: (x>1e-15).astype(int) - (x < -1e-15).astype(int)
    differences, changes = 0, 0
    for key, value in recalculated.items():
        for ref in ("zero", "splat", "height"):
            if key[-2] == ref:
                continue
            other = key[:-2]+(ref, key[-1])
            published = np.array([float(B[other][f])-float(B[key][f])
                                  for f in ("mse", "inside", "outside")])
            changes += int(np.sum(signs(recalculated[other]-value) != signs(published)))
            differences += 3
    result = dict(rows=nr, fits=nr//2, B_pairs=len(seen), max_abs_diff=err,
                  exact_prediction_hashes=matches, contrasts=differences, sign_changes=changes)
    print(json.dumps(result, sort_keys=True))
    check(nr == (60 if short else 3840) and changes == 0, "counts or sign changes")


def noise_check(g, difference, sigma, start, compare):
    for j, arr in enumerate(difference):
        rng = np.random.Generator(np.random.PCG64([29, g, start+j]))
        compare("noise", np.max(abs(arr-sigma*rng.standard_normal((96, 96)))), 0., 1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spice", type=Path, help="optional read-only path to SpiceyPy")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    check(Path.cwd() == ROOT, "run from the root of the isolated working tree")
    if args.spice:
        sys.path.append(str(args.spice.resolve(strict=True)))
    sys.path[:0] = [str(ROOT/"05_算法代码"), str(ROOT/"04_月球数据")]
    run(not args.all)
