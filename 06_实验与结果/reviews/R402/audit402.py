"""Check centers, both eyes, two filters and sealed actual replay. Never opens R391 data."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock402 import (np, A, SRC, ROLES, FULL, EYES, KEYS, FILTERS, GATES, bands, F, BM, CX, CY,
                     DELTA, CROP, BAND, SHAPE, load, save, read, digest, require, job, memory, attest)
from audit391 import view_z


def expect(a, b, why):
    require(np.array_equal(a, b, equal_nan=True), why)


def linear(D):
    mask = np.isfinite(D)
    idx = distance_transform(mask)
    result = D[tuple(idx)]
    grid = np.arange(D.shape[1])
    for y, row in enumerate(D):
        knots = grid[mask[y]]
        if len(knots):
            result[y] = np.interp(grid, knots, row[knots])
    return result


def distance_transform(valid):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~valid, return_indices=True, return_distances=False)


def check_direct(role, p, D, bank, group, interp, dist, counts):
    v, source = p["D"], p["source"]
    ok = np.isfinite(v)
    old = np.isfinite(D)
    h = ~old
    require(v.shape == SHAPE and source.shape == SHAPE and source.dtype.kind == "i"
            and not np.isinf(v).any() and np.all(v[ok] > 0), "direct")
    expect(p["z"], F*BM/v, "metres")
    expect(v[old], D[old], "old d")
    require((source[old] == -2).all() and (source[~ok] == -1).all(), "origins")
    if role in FULL:
        require(ok.all(), "dense")
    for name, mask in (("O", old), ("H", h), ("near", h & (dist <= 4)), ("far", h & (dist > 4))):
        keys, freq = np.unique(source[mask], return_counts=True)
        require({str(i): int(n) for i, n in zip(keys, freq, strict=True)} == counts[name]["source"],
                "source counts")
    if role == "old":
        expect(v, D, "initial")
    elif role in ("row", "classic", "free"):
        ref = interp if role == "row" else bank[role]
        expect(v[h], ref[h], "direct surface")
        require((source[h] == 9).all(), "direct labels")
    elif role in ("pin", "strict"):
        keep = group["source"] != 8 if role == "strict" else np.ones_like(ok)
        expect(ok, keep, "strict support")
        for name in ("source", "slope", "tau", "D", "z"):
            expect(p[name][ok], group[name][ok], "group ablation")
    else:
        require(((source[h] >= 0) & (source[h] <= 8)).all(), "source range")
        if role == "no_anchor":
            require(not np.isin(source[h], [0, 1, 3]).any(), "anchor selection")
        back = source == 8
        expect(v[back], bank["free" if role == "no_anchor" else "classic"][back], "fallback")
        starts = (bank["classic"], bank["classic"], bank["free"], interp,
                  *np.moveaxis(bank["peaks"], -1, 0), bank["peaks"][:, :, 0])
        for i, start in enumerate(starts):
            sel = source == i
            require(np.all(np.abs(v[sel]-start[sel]) <= (0 if i in (0, 7) else 2.000000001)),
                    "fixed or fitted source")
    g, tau = p["slope"], p["tau"]
    require(g.shape == (*SHAPE, 2) and (np.abs(g[ok]) <= .65).all() and (g[old] == 0).all()
            and (tau[old] == .08).all() and ((tau[ok] >= .08) & (tau[ok] <= .42)).all()
            and (tau[source >= 8] == .20).all(), "shape parameters")
    for i, name in enumerate(("sx", "sy")):
        s = np.maximum(.285, .62/(1+1.5*np.abs(g[:, :, i])))
        upper = np.sqrt(np.maximum(.285**2, (dist/3.05)**2-.125**2))
        expect(p[name][ok], np.full(ok.sum(), .285) if role == "pin" else np.minimum(s, upper)[ok],
               "planar width")
    return np.flatnonzero(ok)


def project_cov(f, st, s):
    """Forward differential of (u,v,D); quaternion wxyz, columns are rotated local axes."""
    w, x, y, z = f["quat"][s].T
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]).transpose(2, 0, 1)
    xyz = f["xyz"][s]
    axes = R*f["scale"][s, None, :]
    depth = xyz[:, 2, None, None]
    jac = np.broadcast_to(np.eye(3), axes.shape).copy()
    jac[:, :, 2] = -np.c_[xyz[:, :2], np.full(len(x), BM)]/xyz[:, 2:3]
    transformed = (F/depth)*(jac@axes)
    cov = transformed@transformed.transpose(0, 2, 1)
    return float(np.max(np.abs(cov-st@st.transpose(0, 2, 1))))


def state_check(f, p, ids, old, gray, ref):
    n = len(ids)
    require(set(f) == set(KEYS), "eight fields")
    for key, dims in zip(KEYS, (3, 3, 4, 1, 1, 1, 1, 1), strict=True):
        a = f[key]
        require(a.shape == ((n, dims) if dims > 1 else (n,))
                and a.dtype.kind == ("i" if key in KEYS[5:] else "f") and np.isfinite(a).all(), key)
    expect(f["id"], ids, "compact id")
    keep = old.flat[ids]
    expect(f["born"], ~keep, "birth")
    require((f["parent"] == -1).all() and (f["scale"] > 0).all()
            and np.max(abs((f["quat"]**2).sum(1)-1.)) < 1e-10
            and (f["alpha"] == .96).all(), "lineage and ellipsoid")
    for key in KEYS:
        expect(f[key][keep], ref[key], "changed old field "+key)
    iy, ix = np.divmod(ids, SHAPE[1])
    expect(f["gray"], (gray[iy+34, ix+1184]+.5)/256, "appearance")
    x, y, z = f["xyz"].T
    D = p["D"].flat[ids]
    u, v, r = CX+F*x/z, CY+F*y/z, CX+DELTA+F*(x-BM)/z
    px = float(np.max(np.abs([u-(ix+1184), v-(iy+34), F*BM/z-D, r-(ix+1184-D+DELTA)])))
    dz = float(np.max(np.abs(z-p["z"].flat[ids])))
    require(px <= 1e-8 and dz <= 1e-12 and ((z > .21) & (z < 120)).all()
            and ((r >= 0) & (r <= 2879)).all() and np.all(abs(r-CX-DELTA) <= .65*2880), "camera")
    worst = 0.
    for i in range(0, n, 8192):
        s = slice(i, i+8192)
        subset = ids[s]
        st = np.zeros((len(subset), 3, 3))
        st[:, 0, 0], st[:, 1, 1], st[:, 2, 2] = [p[k].flat[subset] for k in ("sx", "sy", "tau")]
        g = p["slope"].reshape(-1, 2)[subset]
        st[:, 2, :2] = g*np.column_stack([st[:, 0, 0], st[:, 1, 1]])
        worst = max(worst, project_cov(f, st, s))
    require(worst < 1e-9, "chart covariance")
    return dict(kernels=n, max_px=px, z_m=dz, max_chart_px2=worst)


class Camera:
    def __init__(self, params):
        self.__dict__.update(params)

    def project(self, xyz, eye):
        # Match arithmetic order for bit-exact replay of the frozen renderer.
        x = xyz.astype(float)-[eye*self.base, 0., 0.]
        c = self.right_cx if eye else self.cx
        return x[:, :2]/x[:, 2:]*[self.fx, self.fy]+[c, self.cy]


def scalar_composite(depth, ids, colors, opacity):
    t, total, g, z = 1., 0., 0., 0.
    for j in np.lexsort((ids, depth)):
        w = t*opacity[j]
        total += w
        g += w*colors[j]
        z += w*depth[j]
        t *= 1-opacity[j]
    return np.array([g, total, z/total if total > 1e-6 else 0.])


def samples(f, p, eye, variance, view):
    """Independent check at a fixed set of occupied rays, without using projected XYZ conics."""
    ids = f["id"]
    y, x = np.divmod(ids, 512)
    D = p["D"].flat[ids]
    u, v = x+1184.+eye*(DELTA-D), y+34.
    gx, gy = p["slope"].reshape(-1, 2)[ids].T
    sx, sy, tau = (p[k].flat[ids] for k in ("sx", "sy", "tau"))
    uu = (sx*(1-eye*gx))**2+eye*((gy*sy)**2+tau**2)+variance
    uv, vv = -eye*gy*sy**2, sy**2+variance
    peak = np.zeros(3)
    for j in np.linspace(0, len(ids)-1, 17, dtype=int):
        col, row = int(np.floor(u[j]+.5)), int(v[j])
        i = np.flatnonzero((abs(u-col) <= 3*np.sqrt(uu)+1e-8) & (abs(v-row) <= 3*np.sqrt(vv)+1e-8))
        dx, dy = u[i]-col, v[i]-row
        q = (vv[i]*dx**2-2*uv[i]*dx*dy+uu[i]*dy**2)/(uu[i]*vv[i]-uv[i]**2)
        require(not np.any(abs(q-9.) < 1e-9), "ambiguous sample boundary")
        use = i[q <= 9.]
        op = f["alpha"][use]*np.exp(-q[q <= 9.]/2)
        val = scalar_composite(f["xyz"][use, 2], ids[use], f["gray"][use], op)
        peak = np.maximum(peak, abs(val-[view[k][row, col] for k in ("image", "alpha", "z")]))
    require(peak.max() < 1e-7, "scalar sample")
    return peak.tolist()

def lights(v, gray, mask, prior, expected, common=None):
    for k, domain in (("fixed", mask), ("old", prior), ("rest", mask & ~prior)):
        use = domain if common is None else domain & common
        delta = v["image"][use]-gray[use]/255.
        r = expected[k]
        require(r["n"] == int(use.sum()) and abs((delta**2).mean()-r["mse"]) <= 1e-12
                and abs(abs(delta).mean()-r["mae"]) <= 1e-12, "fixed photometry")
        if common is None:
            alpha = v["alpha"][use]
            require(int((alpha > 1e-6).sum()) == r["any"] and int((alpha >= .5).sum()) == r["half"]
                    and abs(alpha.mean()-r["mean_alpha"]) <= 1e-12, "coverage")


def check_view(root, role, band, i, f, p, cam, mask, prior, gray, expected, common):
    import native82_read as renderer
    require(Path(renderer.__file__).resolve() == SRC/"native82_read.py", "renderer import")
    side = EYES[i]
    v = load(root/role/f"{band}_{side}.npz")
    require(set(v) == {"image", "alpha", "mass", "z"}
            and all(np.isfinite(a).all() for a in v.values()), "view fields")
    require(((v["alpha"] >= 0) & (v["alpha"] <= 1)).all()
            and np.array_equal(v["alpha"] > 1e-6, v["z"] > 0)
            and (v["z"] >= 0).all() and (v["mass"] >= 0).all(), "coverage axis")
    lights(v, gray, mask, prior, expected["photometry"])
    if band == "main":
        lights(v, gray, mask, prior, expected["common"], common)
    err = samples(f, p, i, FILTERS[band], v)
    # Replaying the locked projection of the stored fields never calls a matcher.
    saved, trace = renderer.render(cam, f, i, mask, variance=FILTERS[band])
    for key in v:
        expect(saved[key], v[key], "CPU reload "+key)
    require(all(expected[k] == x for k, x in trace.items()), "render trace")
    return v, dict(scalar_max=err, exact_equal=True, tests=17, contributions=trace["contributions"])


def views(root, status, replay):
    check, record, source, loss, prior, layers, dist = attest(root)
    require(read(root/"R402/identity.json") == check, "input changed")
    repo = root/"R401"
    cam = Camera(record["input"]["camera"])
    D, gray, old = source["D"], source["gray8"], layers["old"]
    interp = linear(D)
    bank = load(repo/"peaks.npz", ["classic", "free", "peaks"])
    group = load(repo/"group/direct.npz")
    ref = load(repo/"old/seed.npz")
    saved_common = load(repo/"common.npz")["half"]
    common = loss.copy()
    layers["accept"] = ~old & (group["source"] >= 0) & (group["source"] < 8)
    layers["fallback"] = group["source"] == 8
    layers["change"] = ~old & (abs(group["D"]-bank["classic"]) > .5)
    layers["vertical"] = abs(gray[0][CROP][1:].astype(int)-gray[0][CROP][:-1]) >= 40
    require(layers["accept"].sum() == 5855 and layers["fallback"].sum() == 139917
            and layers["change"].sum() == 2149, "group public counts")
    predictions = {g: {} for g in GATES}
    details, raw = {}, {}
    for role in ROLES:
        status.update(gate="direct", role=role)
        sealed = record["role"][role]
        short = read(repo/role/"check.json")
        for eye in EYES:
            short["main"][eye]["common"] = sealed["main"][eye]["common"]
        require(short == sealed, "check vs outcome")
        p = load(repo/role/"direct.npz")
        ids = check_direct(role, p, D, bank, group, interp, dist, sealed["direct"])
        f = load(repo/role/"seed.npz")
        status.update(gate="geometry")
        info = state_check(f, p, ids, old, gray[0], ref)
        require(info["kernels"] == sealed["audit"]["kernels"], "kernel count")
        centers = np.full(SHAPE, np.nan)
        centers.flat[ids] = f["xyz"][:, 2].astype(float)*1000.
        raw[role] = p["D"]-DELTA
        raw[role][old] = source["code16"][old]/16.
        for table in predictions.values():
            table[role] = centers
        for band in bands(role):
            for i, side in enumerate(EYES):
                status.update(gate=band+"_"+side)
                if replay:
                    v, info[band+"_"+side] = check_view(repo, role, band, i, f, p, cam, loss[i],
                                                         prior[i], gray[i], sealed[band][side],
                                                         saved_common[i])
                else:
                    v = load(repo/role/f"{band}_{side}.npz", ["z", "alpha"])
                if band == "main" and role in FULL:
                    common[i] &= v["alpha"] >= .5
                if i == 0:
                    for gate in GATES:
                        predictions[gate][role+"."+band] = view_z(v["alpha"][CROP], v["z"][CROP], gate)
                del v
        details[role] = info
        del f, p
        memory()
        if replay:
            print("reloaded", role, len(ids), flush=True)
    expect(saved_common, common, "nine-arm intersection")
    require(common.sum((1, 2)).tolist() == record["common_pixels"], "intersection sizes")
    seal = dict(identity=check, filters=FILTERS, strata={k: digest(a) for k, a in layers.items()},
                readouts={g: {m: dict(n=int(np.isfinite(z).sum()), digest=digest(z))
                              for m, z in zs.items()} for g, zs in predictions.items()},
                direct_native={k: digest(a) for k, a in raw.items()},
                common=record["common_pixels"])
    return seal, details, layers, predictions, raw


def full(root, out, status):
    sys.path.insert(0, str(SRC))
    seal, details, *_ = views(root, status, True)
    save(out/"reload.json", details)
    save(out/"seal.json", seal)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("audit402.py ROOT")
    job(Path(sys.argv[1]), "reload", full)
