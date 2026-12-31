"""R391. Read-only checks and prediction derivation. Never opens a reference."""
from pathlib import Path
from hashlib import sha256, file_digest
import json
import os
import sys

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
INDEX = "a351d823c9a7b41afc9c851ff902ff1d26b5c2487e1062411c83468f958578b0"
MAN = "528b764ae30ff5dcee85dbfaf661691f206cb19c7e456c8aed80e9c326ed37a8"
ARMS = ("sparse", "swap", "nearest", "row", "repeat")
EYES = ("left", "right")
STAGES = ("initial", "final")
GATES = ("half", "native")
CROP = np.s_[34:418, 1184:1696]
SHAPE = (384, 512)
BAND = (432, 2880)
F, BM, DELTA, CX, CY = 4161.221, .176252, 209.059, 1445.077, 216.186
FB = F * 176.252  # mm px
META = ("id", "parent", "born")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def plain(p):
    require(not (p.is_symlink() or p.is_junction()), "linked " + p.name)
    return p


def sha(p):
    with plain(p).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(plain(p).read_text("utf8"))


def save(p, obj):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def digest(a):
    a = np.ascontiguousarray(a)
    head = dict(shape=list(a.shape), dtype=a.dtype.str)
    h = sha256(json.dumps(head, sort_keys=True, separators=(",", ":")).encode()+b"\n")
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def load(p, keys=None):
    with np.load(plain(p), allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def packages(root):
    p, q = PUB/"R384/support.json", PUB/"R387/manifest.json"
    require(sha(p) == INDEX and sha(q) == MAN, "public lock drift")
    meta, manifest = read(p), read(q)
    model = plain(root/"R387")
    require(sha(model/"manifest.json") == MAN, "local manifest")
    files = manifest["files"]
    require(len(files) == 80 and set(manifest["inputs"]) == {"inputs", "proposals"}, "inventory")
    total = 0
    for path, val in files.items():
        f = model/path
        plain(f.parent)
        require(sha(f) == val, "file " + path)
        total += f.stat().st_size
    src = {}
    for name, fields in (("inputs", ("gray8", "core", "origins", "rig")),
                         ("proposals", ("code16", "D"))):
        f = plain(root/"R384")/(name+".npz")
        require(sha(f) == meta[name]["sha256"] == manifest["inputs"][name], name)
        part = load(f, fields)
        for key, value in part.items():
            require(digest(value) == meta[name]["arrays"][key]["sha256"], "array " + key)
        src.update(part)
    pub, checks = (read(PUB/"R387"/f) for f in ("results.json", "verification.json"))
    require(checks["manifest_sha256"] == MAN and checks["files"] == 80
            and checks["bytes"] == total, "readback inventory")
    for name in ARMS:
        for a, b in (("restart", "initial_params"), ("encoded", "initial")):
            require(files[f"{name}/{a}.npz"] == files[f"{name}/{b}.npz"], "restart")
    for f in ("initial", "initial_params", "seed", "providers", "restart", "encoded"):
        require(files[f"nearest/{f}.npz"] == files[f"repeat/{f}.npz"], "unequal start")
    settings, cam, archive = (read(model/(f+".json")) for f in ("settings", "camera", "results"))
    require(settings["steps"] == 60 and settings["seed"] == 78 and settings["threads"] == 1
            and settings["arms"] == list(ARMS) and settings["input_index"] == INDEX
            and settings["rates"] == [.035, .006, .018, .04, .035], "prescription")
    require(cam["input_hashes"] == manifest["inputs"] and cam["band_y"] == 768
            and cam["core"] == [1184, 34, 1696, 418] and all(cam[k] == settings[k] for k in cam),
            "camera source")
    require(archive["input"].pop("camera") == cam["camera"], "camera match")
    require(archive["rows"] == pub["rows"] and archive["input"] == pub["input"]
            and archive["pairs"] == pub["pairs"], "published archive")
    return src, pub, checks, cam["camera"]


def calibration(src, camera, root):
    rig = [3312, 432, F, F, 1655.077, CY, BM]
    np.testing.assert_allclose(src["rig"], rig, atol=1e-10, rtol=0)
    np.testing.assert_allclose(src["origins"], [[-210, 768], [-.941, 768]], atol=1e-10, rtol=0)
    np.testing.assert_allclose([camera[k] for k in ("width", "height", "fx", "fy", "base",
                                                   "cx", "cy", "right_cx")],
                               [2880, 432, F, F, BM, CX, CY, CX+DELTA], atol=1e-10, rtol=0)
    require(tuple(src["core"]) == (1394, 34, 1906, 418) and src["gray8"].shape == (2, *BAND)
            and src["gray8"].dtype == np.uint8, "input coordinate system")
    code = src["code16"]
    require(code.shape == SHAPE and code.dtype == np.int16, "initial")
    old = code != -3360
    d = np.where(old, code/16., np.nan)
    require(old.sum() == 50836 and (d <= 0).sum() == 529 and d[old].min() >= -209
            and d[old].max() <= 1166, "native search")
    D = d+DELTA
    require(np.array_equal(D, src["D"], equal_nan=True), "offset")
    n = load(root/"native.npz")
    for k, v in dict(code16=code, d=d, D=D, z=F*BM/D).items():
        require(np.array_equal(n[k], v, equal_nan=True), "axis " + k)
    loss = np.zeros((2, *BAND), bool)
    loss[0][CROP], loss[1, 34:418, 18:1905] = True, True
    prior = np.zeros_like(loss)
    prior[0][CROP] = old
    y, x = np.nonzero(old)
    # Native original coordinates, round ties upward.
    ur = (16*(x+1184)+8-code[old])//16
    prior[1, 34+y, ur] = True
    require(np.array_equal(loss, n["loss"]) and np.array_equal(prior, n["old"])
            and prior[1].sum() == 47823 and not np.any(prior & ~loss), "binocular masks")
    return d, loss, prior


def reconstruct(d):
    """Use the prescribed EDT tie convention. Rebuild relocation with integer radii."""
    ok = np.isfinite(d)
    require(ok.any() and not np.isinf(d).any(), "empty initial")
    width = d.shape[1]
    grid = np.arange(d.size).reshape(d.shape)
    old = np.where(ok, grid, -1)
    yy, xx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    near = yy.astype(np.int64)*width+xx
    r2 = (grid//width-yy)**2+(grid % width-xx)**2
    move = old.copy()
    far = np.full(d.size, -1)
    np.maximum.at(far, near[~ok], r2[~ok])
    tied = (~ok) & (r2 == far[near])
    dest = np.full(d.size, d.size)
    np.minimum.at(dest, near[tied], grid[tied])
    displaced = np.flatnonzero(dest < d.size)
    move.flat[displaced] = -1
    move.flat[dest[displaced]] = displaced
    row = near.copy()
    linear = d.ravel()[near]
    for j, line in enumerate(d):
        ix = np.flatnonzero(ok[j])
        if not ix.size:
            continue
        x = np.arange(width)
        k = np.searchsorted(ix, x)
        lo, hi = ix[np.maximum(0, k-1)], ix[np.minimum(k, ix.size-1)]
        take = np.where(ok[j], x, np.where(line[lo] <= line[hi], lo, hi))
        row[j] = j*width+take
        linear[j] = np.interp(x, ix, line[ix])
    return dict(sparse=old, swap=move, nearest=near, row=row, repeat=near), linear, r2


def copy_d(d, ix):
    ans = np.full(d.shape, np.nan)
    keep = ix >= 0
    ans[keep] = d.ravel()[ix[keep]]
    require(np.array_equal(np.isfinite(ans), keep), "chained donor")
    return ans


def view_z(a, z, gate):
    require(gate in GATES and a.shape == z.shape, "gate")
    mask = a >= .5 if gate == "half" else a > 1e-6
    require(np.isfinite(a).all() and np.isfinite(z).all() and np.all(z[mask] > 0),
            "view axis")
    return np.where(mask, z.astype(np.float64)*1000., np.nan)

def physical(f, ids, params=None, ideal=None, gray=None):
    n = ids.size
    for k, shape in dict(xyz=(n, 3), scale=(n, 3), quat=(n, 4), alpha=(n,), gray=(n,)).items():
        a = f[k]
        require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), k)
    for a in ([f] if params is None else [f, params]):
        require(all(a[k].shape == (n,) and a[k].dtype.kind in "iu" for k in META)
                and np.array_equal(a["id"], ids) and (a["parent"] == -1).all()
                and (a["born"] == 0).all(), "lineage")
    x, y, z = f["xyz"].astype(float).T
    ul, v, ur = CX+F*x/z, CY+F*y/z, CX+DELTA+F*(x-BM)/z
    D = F*BM/z
    require(((z > .21) & (z < 120.) & (v >= 0) & (v <= 431)).all()
            and np.all(abs(v-CY) <= .65*432), "vertical or axial")
    for u, c in ((ul, CX), (ur, CX+DELTA)):
        require(((u >= 0) & (u <= 2879) & (abs(u-c) <= .65*2880)).all(), "eye")
    norm = np.linalg.norm(f["quat"].astype(float), axis=1)
    require(np.all(abs(norm-1) < 2e-6) and np.all(f["scale"] > 0)
            and all(((f[k] >= 0) & (f[k] <= 1)).all() for k in ("alpha", "gray")), "physical")
    if ideal is not None:
        iy, ix = np.divmod(ids, 512)
        np.testing.assert_allclose([ul, v, D], [ix+1184, iy+34, ideal.ravel()[ids]+DELTA],
                                   atol=1e-9, rtol=0)
        np.testing.assert_allclose(f["scale"], z[:, None]*[.67/F, .60/F, .28/F], atol=1e-12)
        require(np.all(f["quat"] == [1, 0, 0, 0]) and np.all(f["alpha"] == .65)
                and np.array_equal(f["gray"], (gray[iy+34, ix+1184]+.5)/256.), "seed")
    if params is not None:
        for k, ncols in zip("pqsac", (3, 4, 3, 1, 1), strict=True):
            require(params[k].shape == (n, ncols) and np.isfinite(params[k]).all(), "block")
        a, b, c = params["p"].astype(float).T
        q = params["q"].astype(float)
        np.testing.assert_allclose(q/np.linalg.norm(q, axis=1, keepdims=True),
                                   f["quat"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(np.exp(params["s"].astype(float)), f["scale"], rtol=1e-6, atol=0)
        for key, t in (("alpha", "a"), ("gray", "c")):
            np.testing.assert_allclose(1/(1+np.exp(-params[t].astype(float).ravel())),
                                       f[key], rtol=0, atol=1e-6)
    else:
        a, b, c = ul, v, D
    err = float(np.max(np.abs([ul-a, v-b, D-c, ur-(a-c+DELTA)])))
    require(err < .002, "projection")
    return err


def view(viewfile, n, mask, prior, gray, sealed, bound):
    v = load(viewfile)
    a, z, g, m, r = (v[k] for k in ("alpha", "z", "image", "mass", "radius"))
    require(all(t.shape == BAND and np.isfinite(t).all() for t in (a, z, g))
            and np.all((a >= 0) & (a <= 1.00001)) and np.array_equal(a > 1e-6, z > 0)
            and (z >= 0).all(), "composite")
    require(m.shape == r.shape == (n,) and np.isfinite(m).all() and np.all(m >= 0)
            and np.all(r >= 0) and not np.any((m > 0) & (r == 0)), "mass and radius")
    total = a[mask].sum(dtype=float)
    gap = abs(total-m.sum(dtype=float))/max(total, 1)
    require(gap <= 1e-5 and abs(gap-bound) < 1e-10, "mass agreement")
    for k, region in (("full", mask), ("prior", prior), ("rest", mask & ~prior)):
        t = sealed[k]
        mse = ((g[region].astype(float)-gray[region]/255.)**2).mean()
        require(t["n"] == region.sum() and t["half"] == (a[region] >= .5).sum()
                and t["positive"] == (a[region] > 1e-6).sum()
                and abs(t["mse"]-mse) < 1e-12, "readout " + k)
    return v


def audit(root):
    src, pub, checks, camera = packages(plain(root))
    model = root/"R387"
    d, loss, old = calibration(src, camera, model)
    providers, linear, r2 = reconstruct(d)
    gray = src["gray8"]
    direct = {k: copy_d(d, ix) for k, ix in providers.items() if k != "repeat"}
    direct["linear"] = linear
    require((providers["nearest"] != providers["row"]).sum() == 127341
            and (direct["nearest"] != direct["row"]).sum() == 125012
            and (np.isfinite(direct["swap"]) & ~np.isfinite(d)).sum() == 5806
            and np.isnan(d).all(1).sum() == 24, "published provider counts")
    pred = {k: FB/(v+DELTA) for k, v in direct.items()}
    zsets = {k: pred.copy() for k in GATES}
    evidence = {}
    for arm in ARMS:
        folder = model/arm
        ix = providers[arm]
        donor = load(folder/"providers.npz")["source"]
        require(donor.dtype.kind == "i" and np.array_equal(donor, ix), "donor " + arm)
        ideal = direct["nearest" if arm == "repeat" else arm]
        ids = np.flatnonzero(ix >= 0)
        base = pub["rows"][arm]
        require(read(folder/"report.json") == base, "per-arm report")
        hist = load(folder/"history.npz")
        require(hist["mse"].shape == (60, 2) and hist["grad_norm"].shape == (60, 6)
                and all((np.isfinite(a) & (a >= 0)).all() for a in hist.values())
                and (hist["grad_norm"].max(0) > 0).all(), "history")
        seed = load(folder/"seed.npz")
        physical(seed, ids, ideal=ideal, gray=gray[0])
        del seed
        stages = {}
        for stage, suffix in zip(STAGES, ("0", "60"), strict=True):
            f, p = (load(folder/(stage+t+".npz")) for t in ("", "_params"))
            err = physical(f, ids, p)
            if stage == "initial":
                y, x = np.divmod(ids, 512)
                np.testing.assert_allclose(p["p"].T, [x+1184, y+34, ideal.ravel()[ids]+DELTA],
                                           rtol=0, atol=.002)
                require(np.all(f["quat"] == [1, 0, 0, 0]), "encoded rotation")
                np.testing.assert_allclose(f["scale"], f["xyz"][:, 2:].astype(float)*[.67/F, .60/F, .28/F],
                                           rtol=2e-6, atol=0)
                np.testing.assert_allclose(f["alpha"], .65, atol=1e-6)
                np.testing.assert_allclose(f["gray"], (gray[0, y+34, x+1184]+.5)/256., atol=1e-6)
                init = {k: digest(v) for k, v in p.items()}
                subset = np.isfinite(d).ravel()[ids]
                if arm == "sparse":
                    ref = f
                else:
                    pos = np.searchsorted(ref["id"], ids[subset])
                    require(all(np.array_equal(a[subset], ref[k][pos]) for k, a in f.items()),
                            "shared encoded inputs")
            else:
                require(all(init[k] != digest(p[k]) for k in "pqsac"), "inactive block")
            rec = base[stage]
            check = checks["arms"][arm][stage]
            require(rec["kernels"] == len(ids) and check["min_eigen_m2"] > 0 and check["px"] < .002
                    and len(rec["reload"]) == len(check["checks"]) == 2, "published reload")
            for item in rec["reload"]+check["checks"]:
                require(item["common"] > 0 and item["lost"] == item["gained"] == 0
                        and max(item["max_gray"], item["max_alpha"]) < 1e-5
                        and item["max_z_mm"] < .02, "reload mismatch")
            stages[stage] = dict(kernels=int(ids.size), max_uvD_right_px=err,
                                 mass_relative=rec["mass_relative"])
            for i, eye in enumerate(EYES):
                filename = stage+"_"+eye+".npz"
                v = view(folder/filename, len(ids), loss[i], old[i], gray[i],
                         rec["eyes"][i], rec["mass_relative"][i])
                if arm == "repeat" and stage == "initial":
                    other = load(model/"nearest"/filename)
                    require(all(np.array_equal(v[k], other[k]) for k in ("image", "alpha", "z", "radius")),
                            "restart view")
                    del other
                if eye == "left":
                    for gate in GATES:
                        zsets[gate][arm+suffix] = view_z(v["alpha"][CROP], v["z"][CROP], gate)
                del v
            del p, f
        evidence[arm] = dict(provider_hash=digest(ix), stages=stages)
    h = model/"nearest"
    r = model/"repeat"
    distinct = {key: sha(h/(key+".npz")) != sha(r/(key+".npz"))
                for key in ("history", "final", "final_params", "final_left", "final_right")}
    require(all(distinct.values()), "identical final files, investigate")
    left = gray[0]
    high = (maximum_filter(left, 5)-minimum_filter(left, 5))[CROP] >= 40
    layers = dict(old=np.isfinite(d), high=high, near=r2 <= 16, same=direct["nearest"] == direct["row"])
    layers["contrast"] = abs(left[CROP][:, 4:].astype(int)-left[CROP][:, :-4]) >= 40
    seal = dict(manifest=MAN, input_index=INDEX, files=80, bytes=checks["bytes"],
                fields=evidence, distinct_end=distinct,
                layers={k: digest(v) for k, v in layers.items()},
                predictions_mm={g: {k: dict(sha256=digest(a), n=int(np.isfinite(a).sum()))
                                    for k, a in zs.items()} for g, zs in zsets.items()})
    return seal, zsets, layers, direct


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("audit391.py ROOT NEW_SEAL")
    seal, _, _, _ = audit(Path(sys.argv[1]))
    save(Path(sys.argv[2]), seal)
    print("Sealed", seal["files"], "files")
