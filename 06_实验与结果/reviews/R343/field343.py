"""CPU replay of E062 left-camera opacity and contribution diagnostics. No trainer."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/p) for p in ("R333", "R334")]
import geometry333 as g
import score333 as reader
import verify_field as vf
from e062_audit import change, locate, MANIFEST

ARMS = ("fixed", "axis", "adaptive")
BLOCK = 16


def identity(folder, record):
    import json
    assert vf.sha(record) == MANIFEST
    lock = json.loads(record.read_bytes())
    for k, value in dict(fx=vf.F, fy=vf.F, cx=vf.CX, cy=vf.CY, base=vf.B,
                         width=vf.W, height=vf.H).items():
        assert abs(lock["config"]["camera"][k]-value) < 1e-12
    keys = ("init", "mid", "final", "change40", "change80", "init_view", "final_view")
    hashes = {}
    for arm in ARMS:
        for k in keys:
            path = f"{arm}/{k}.npz"
            digest = vf.sha(folder/path)
            assert digest == lock["files"][path]
            hashes[path] = digest
    for k in ("init", "init_view"):
        assert len({hashes[f"{a}/{k}.npz"] for a in ARMS}) == 1
    return hashes


def model(folder, arm, hashes):
    def event(step):
        name = f"{arm}/change{step}.npz"
        return reader.fields(folder/name, hashes[name], ("gone", "parent", "children"))

    def field(stage):
        name = f"{arm}/{stage}.npz"
        audit = vf.check_field(folder/name, initial=(stage == "init"))
        assert audit["ok"] and audit["sha256"] == hashes[name], (name, audit.get("reason"))
        f, extra = vf.load_field(folder/name)
        assert not extra
        return f

    first = field("init")
    old = first
    history = first["id"]
    roots = np.arange(len(history))
    for stage, step in (("mid", 40), ("final", 80)):
        curr, info = field(stage), event(step)
        change(old, curr, info, step, history)
        history = np.r_[history, info["children"]]
        prev = np.where(curr["born"] == step, curr["parent"], curr["id"])
        roots = roots[locate(old, prev)]
        old = curr
    return first, old, roots


def domain(polar):
    source = reader.fields(polar/"run/predictions/A_30.npz", reader.START, ("disparity_px",))
    scan = reader.fields(polar/"eval/A.npz", reader.REFERENCE, ("depth_m", "disparity_px", "q"))
    original, truth, dt, q, tt = (v[g.CROP] for v in
                                (source["disparity_px"], scan["depth_m"], scan["disparity_px"],
                                 scan["q"], reader.terrain()))
    assert q.dtype == tt.dtype == bool and original.shape == truth.shape == dt.shape == q.shape == g.SHAPE
    original, truth, dt = (v.astype(float) for v in (original, truth, dt))
    assert (np.isfinite(truth[q]) & (truth[q] > 0)).all()
    assert np.allclose(dt[q], g.FB/truth[q], atol=1e-9, rtol=0.)
    bands = g.bands()
    main = bands["pooled"] & q & tt & np.isfinite(original) & (original > 0.)
    start = g.disparity(original)
    y, x = np.nonzero(main)
    bad = abs(start[main]-truth[main]) > 1.
    return dict(uv=np.column_stack((x, y)), source=start[main], truth=truth[main],
                coarse=bad, fine=~bad & (abs(original[main]-dt[main]) <= 1.),
                windows={k: m[main] for k, m in bands.items()})


def view(folder, arm, stage, hashes, d):
    name = f"{arm}/{stage}_view.npz"
    v = reader.prediction(folder/name, hashes[name])
    u, y = d["uv"].T
    out = {k: a[y, u].astype(float) for k, a in v.items()}
    out["valid"] = g.validity(out["z"], out["alpha"])[1]["positive"]
    out["good"] = out["valid"] & (abs(out["z"]-d["truth"]) <= 1.)
    return out


def project(xyz):
    return xyz[:, :2]*g.F/xyz[:, 2:]+[g.CX, g.CY]


def prepare(f):
    xyz = f["xyz"].astype(float)
    sigma, _, _ = vf.ellipsoid(f["scale"], f["quat"])
    uv, c, _ = vf.project(xyz, sigma, 0.)
    c = (c+c.transpose(0, 2, 1))*.5
    eig = np.linalg.eigvalsh(c)
    assert eig.min() > 0 and xyz[:, 2].min() > .2
    c += .3*np.eye(2)
    half = np.trace(c, axis1=1, axis2=2)/2
    radius = np.ceil(3*np.sqrt(half+np.sqrt(np.maximum(.1, half**2-np.linalg.det(c)))))[:, None]
    # Half-open 16-pixel tile rectangle. Final attribution also checks against the archive.
    lo = np.trunc((uv-radius)/BLOCK).astype(int)
    hi = np.trunc((uv+radius+BLOCK-1)/BLOCK).astype(int)
    return dict(uv=uv, inv=np.linalg.inv(c), sigma=sigma, major=eig[:, 1],
                z=xyz[:, 2], alpha=f["alpha"].astype(float), gray=f["gray"].astype(float),
                lo=lo, hi=hi, order=np.argsort(xyz[:, 2], kind="stable"))


def weights(a):
    """Unnormalized front-to-back weights with exclusion of the stopping kernel."""
    after = np.cumprod(1.-a, axis=1)
    raw = np.empty_like(a)
    raw[:, 0] = a[:, 0]
    raw[:, 1:] = a[:, 1:]*after[:, :-1]
    return np.where(after >= 1e-4, raw, 0.), raw


def ratio(x, y):
    return np.divide(x, y, out=np.full(np.shape(y), np.nan), where=y > 0)


def block(field, which, uv, root, root_uv, birth_z, owner, source, truth):
    """One field block; kernels are already in stable front-to-back order."""
    px = field["uv"][which]
    du = uv[:, :1]-px[:, 0]
    dv = uv[:, 1:]-px[:, 1]
    inv = field["inv"][which]
    power = -.5*(du*du*inv[:, 0, 0]+2*du*dv*inv[:, 0, 1]+dv*dv*inv[:, 1, 1])
    a = np.minimum(.99, np.exp(power)*field["alpha"][which])
    a[a < 1./255.] = 0.
    z = field["z"][which]
    w, raw = weights(a)
    coverage = w.sum(1)
    result = dict(alpha=coverage, z=ratio(w @ z, coverage), gray=w @ field["gray"][which])
    same = root[which][None, :] == owner[:, None]
    solo, _ = weights(np.where(same, a, 0.))
    theoretical = 1.-np.prod(np.where(same, 1.-a, 1.), axis=1)
    direct = (w*same).sum(1)
    uncut = (raw*same).sum(1)
    result.update(solo=theoretical, own_raw=direct, own_no_stop=uncut,
                  external_block=np.maximum(0., theoretical-uncut),
                  stop_loss=np.maximum(0., uncut-direct), own_z=ratio(solo @ z, solo.sum(1)))
    # Recompute without the family, including kernels that used to be behind the stop.
    without, _ = weights(np.where(same, 0., a))
    result["without_z"] = ratio(without @ z, without.sum(1))
    result["without_alpha"] = without.sum(1)
    # Compress the actual contributors for feature statistics.
    i, k = np.nonzero(w > 0.)
    j = which[k]
    b = root[j]
    mass = w[i, k]

    def avg(value):
        return ratio(np.bincount(i, weights=mass*value, minlength=len(uv)), coverage)

    dz2 = (z[k]-result["z"][i])**2
    plane2 = ((uv[i]-root_uv[b])**2).sum(1)
    far = plane2 > 16
    away = abs(birth_z[b]-source[i]) > 1.
    old_good = abs(birth_z[b]-truth[i]) <= 1.
    new_good = abs(z[k]-truth[i]) <= 1.
    cov = field["sigma"][j]
    unit = np.column_stack(((uv[i]-[g.CX, g.CY])/g.F, np.ones(len(i))))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    line = np.einsum("ni,nij,nj->n", unit, cov, unit)
    # Every term below is defined for each address, not pooled over all kernels.
    result.update(sd=np.sqrt(avg(dz2)), thick=np.sqrt(avg(cov[:, 2, 2])),
                  combined=np.sqrt(avg(dz2+cov[:, 2, 2])), los=np.sqrt(avg(line)),
                  major_px=np.sqrt(avg(field["major"][j])),
                  origin_px=avg(np.sqrt(plane2)), own=avg(plane2 == 0),
                  neighbor=avg((plane2 > 0) & ~far), far=avg(far), away=avg(away),
                  either=avg(far | away), both=avg(far & away), from_good=avg(old_good),
                  stay=avg(old_good & new_good), enter=avg(~old_good & new_good),
                  leave=avg(old_good & ~new_good), never=avg(~old_good & ~new_good),
                  local_enter=avg(~far & ~old_good & new_good),
                  own_enter=avg((plane2 == 0) & ~old_good & new_good),
                  foreground=avg(z[k] < truth[i]-1.), background=avg(z[k] > truth[i]+1.),
                  frozen_z=avg(birth_z[b]), mean_abs_shift=avg(abs(z[k]-birth_z[b])))
    valid = coverage > 0
    for keys in (("stay", "enter", "leave", "never"), ("own", "neighbor", "far")):
        assert np.allclose(sum(result[q] for q in keys)[valid], 1., atol=1e-10, rtol=0)
    return result


def replay(f, first, roots, d):
    initial = first["xyz"].astype(float)
    uv0 = project(initial)
    root_uv = np.rint(uv0).astype(np.int64)
    assert abs(uv0-root_uv).max() < .001
    assert (root_uv >= 0).all() and (root_uv < [vf.W, vf.H]).all()
    assert len(np.unique(root_uv, axis=0)) == len(root_uv)
    yx = d["uv"][:, ::-1]
    address = np.full(g.SHAPE, -1, dtype=np.int64)
    address[root_uv[:, 1], root_uv[:, 0]] = np.arange(len(root_uv))
    owner = address[tuple(yx.T)]
    field = prepare(f)
    n = len(initial)
    members = np.bincount(roots, minlength=n)
    family_z = ratio(np.bincount(roots, weights=field["z"], minlength=n), members)
    birth_z = initial[:, 2]
    output = dict(root_here=owner >= 0, birth_z=np.where(owner >= 0, birth_z[owner], np.nan),
                  alive=(owner >= 0) & (members[owner] > 0),
                  family_z=np.where(owner >= 0, family_z[owner], np.nan))
    # Visit only tiles containing main-domain addresses; keep contributors from anywhere.
    cells = d["uv"]//BLOCK
    code = cells[:, 1]*1000+cells[:, 0]
    ordered = np.argsort(code)
    groups = np.split(ordered, np.flatnonzero(np.diff(code[ordered]))+1)
    order = field["order"]
    lo, hi = field["lo"][order], field["hi"][order]
    for take in groups:
        x, y = cells[take[0]]
        which = order[(lo[:, 0] <= x) & (lo[:, 1] <= y) & (x < hi[:, 0]) & (y < hi[:, 1])]
        if not len(which):
            continue
        row = block(field, which, d["uv"][take], roots, root_uv, birth_z,
                    owner[take], d["source"][take], d["truth"][take])
        for name, values in row.items():
            if name not in output:
                output[name] = np.full(len(owner), np.nan)
            output[name][take] = values
    for name in ("alpha", "gray", "solo", "own_raw", "own_no_stop", "external_block",
                 "stop_loss", "without_alpha"):
        np.nan_to_num(output[name], copy=False, nan=0.)
    return output
