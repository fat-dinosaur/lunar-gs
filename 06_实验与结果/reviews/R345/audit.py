"""R345. CPU-only probes of the E062 Python trainer. No observations or GPU."""
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "05_算法代码" / "ellipsoid_gs"
sys.path.insert(0, str(SRC))
import field
import train_core as core
import train
from render41 import matrix

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
train.cv2.setNumThreads(1)


class Cpu:
    """Redirect the four device allocations and fused Adam. No source edits."""
    dtype = torch.float32
    cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                           max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)

    def __getattr__(self, name):
        return getattr(torch, name)

    def as_tensor(self, a, *, device, dtype):
        assert device == "cuda"
        return torch.as_tensor(a, device="cpu",
                               dtype=self.dtype if dtype == torch.float32 else dtype).clone()

    def zeros(self, shape, *, device):
        assert device == "cuda"
        return torch.zeros(shape, dtype=self.dtype)

    @staticmethod
    def adam(params, **kw):
        assert kw.pop("fused") and not kw["foreach"]
        return torch.optim.Adam(params, fused=False, **kw)


cpu = Cpu()
cpu.optim = SimpleNamespace(Adam=cpu.adam)
core.torch = train.torch = cpu
K = field.Rig(1281, 385, 2073.606492738691, 2073.606492738691,
              640.2096481323242, 192.082389831543, .30156027102057065)
arr = core.array
maxerr = lambda a, b: float(np.max(np.abs(a - b)))


def seeds(n=50, k=K):
    uv = np.tile([762.3, 187.4], (n, 1))
    xyz = k.inverse(uv, np.full(n, 200.))
    return dict(xyz=xyz, scale=np.tile([.003, .002, .006], (n, 1)),
                quat=np.tile([1., 0., 0., 0.], (n, 1)), alpha=np.full(n, .65),
                gray=np.full(n, .42), id=np.arange(n, dtype=np.int64),
                parent=np.full(n, -1, np.int64), born=np.zeros(n, np.int64))


def project(k, x, eye):
    X, Y, Z = x
    return np.array([k.cx + k.fx * (X - eye * k.base) / Z, k.cy + k.fy * Y / Z])


def projection():
    k = field.Rig(901, 361, 812., 714., 418.25, 170.83, .23)
    s = seeds(1, k)
    s["quat"][0] = np.array([1., 2., 3., 4.]) / np.sqrt(30.)
    # Explicit active rotation in wxyz convention, independent of SciPy.
    r = np.array([[-20., 4., 22.], [20., -10., 20.], [10., 28., 4.]]) / 30.
    # Use a non-centred, metric point with positive disparity.
    x = s["xyz"][0] = np.array([.32, -.11, 1.8])
    m = core.Model(k, s)
    axes = r * s["scale"][0]
    geom = [maxerr(arr(m.xyz())[0], x), maxerr(arr(core.rotation(m.q))[0], r),
            maxerr(field.covariance(s["quat"], s["scale"])[0], axes @ axes.T)]
    pixel, heat = [], []
    for eye in (0, 1):
        p = project(k, x, eye)
        _, pv, _, _ = matrix(k, eye * k.base)
        clip = pv @ np.r_[x, 1.]
        wh = np.array([k.width, k.height])
        pixel.append(maxerr(((clip[:2] / clip[3] + 1) * wh - 1) / 2, p))
        shift = np.array([.21, -.14, .8])
        shifted = (x + shift) - (np.array([eye * k.base, 0., 0.]) + shift)
        pixel.append(maxerr(k.project(shifted[None])[0], p))
        mm = field.Rig(k.width, k.height, k.fx, k.fy, k.cx, k.cy, 1000 * k.base)
        pixel.append(maxerr(project(mm, 1000 * x, eye), p))
        g = np.array([2.1, -1.3])
        ndc = torch.tensor([np.r_[g * wh / 2, 0.].tolist()], dtype=torch.float64)
        m.sensitivity(eye, ndc, torch.ones(1))
        e = 1e-4
        fd = [abs(g @ (project(k, x + e * v, eye) - project(k, x - e * v, eye))
                  / (2 * e)) for v in axes.T]
        heat.append(maxerr(arr(m.heat)[0, eye], np.r_[fd, np.linalg.norm(g)]))
    assert max(geom + pixel) < 1e-9 and max(heat) < 1e-6
    return dict(geometry_max=max(geom), projection_px=max(pixel), sensitivity_max=max(heat))


def crop():
    """Run the actual crop against an in-memory, fabricated bundle. No disk input."""
    shape = (793, 1607)
    l = np.full(shape, 1024, np.uint16)
    ok = np.ones(shape, dtype=bool)
    d = np.full(shape, np.nan, np.float32)
    cols = np.array([130, 301, 775, 1201])
    d[408 + 193, 326 + cols] = 200.
    intrinsic = [[K.fx, 0., K.cx + 326], [0., K.fy, K.cy + 408], [0., 0., 1.]]
    b = io.BytesIO()
    np.savez(b, left=l, right=l, valid_left=ok, valid_right=ok, K=intrinsic,
             baseline_m=K.base)
    b.seek(0)
    meta = {"views": {"A_30": {"input_sha256": "fixture"}}}
    with patch.object(train, "load", return_value=meta), patch.object(train, "sha", return_value="fixture"), \
            patch.object(train, "stereo", return_value=d):
        k, disp, image, valid = train.observations(b)
    s = field.create(k, disp, image[0])
    assert maxerr(np.array(list(vars(k).values())), list(vars(K).values())) < 1e-9
    assert np.allclose(image, np.sqrt(1024 / 4095))
    x = np.rint(k.project(s["xyz"])[:, 0]).astype(int)
    assert np.array_equal(x, cols[1:])
    admitted = np.stack([valid[0, 193, x], valid[1, 193, x - 200]], 1)
    assert admitted.tolist() == [[False, True], [True, True], [True, False]]
    assert np.all(valid.sum((1, 2)) == 913 * 385)
    expected = 3 * K.base / 200 * np.array([.57, .53, .21])
    assert maxerr(s["scale"], expected) < 1e-9
    return dict(mask_pixels=valid.sum((1, 2)).tolist(), root_u_px=x.tolist(),
                root_in_loss=admitted.tolist(), scales_m=s["scale"][0].tolist())


class Probe:
    """Smooth sample renderer. Input order, no culling, clipping or CUDA kernels."""
    def __init__(self, eye, offsets):
        self.eye = eye
        self.xy = np.array([762.3 - eye * 200., 187.4]) + np.array(offsets)

    def __call__(self, *, means3D, means2D, opacities, colors_precomp, scales, rotations):
        x, y, z = means3D.unbind(1)
        a, b = (x - self.eye * K.base) / z, y / z
        u = K.cx + a * K.fx + means2D[:, 0] * K.width / 2
        v = K.cy + b * K.fy + means2D[:, 1] * K.height / 2
        axes = core.rotation(rotations) * scales[:, None, :]
        dx = K.fx * (axes[:, 0] - a[:, None] * axes[:, 2]) / z[:, None]
        dy = K.fy * (axes[:, 1] - b[:, None] * axes[:, 2]) / z[:, None]
        xx, yy = .3 + (dx * dx).sum(1), .3 + (dy * dy).sum(1)
        xy = (dx * dy).sum(1)
        px, py = means3D.new_tensor(self.xy).T
        du, dv = px - u[:, None], py - v[:, None]
        q = (yy[:, None] * du**2 - 2 * xy[:, None] * du * dv +
             xx[:, None] * dv**2) / (xx * yy - xy**2)[:, None]
        alpha = opacities * (-.5 * q).exp()
        trans = torch.cat((torch.ones_like(alpha[:1]), (1 - alpha).cumprod(0)[:-1]))
        return (colors_precomp.T @ (trans * alpha))[:, None, :], torch.ones_like(z)


def gradients():
    s = seeds(1)
    s["quat"][0] = np.array([1., 2., 3., 4.]) / np.sqrt(30.)
    m = core.Model(K, s)
    cams = [Probe(i, [(1.1, .4), (-.2, 1.7), (2.8, -.9)]) for i in range(2)]
    image = torch.tensor([[[.08, .12, .55]], [[.14, .52, .28]]], dtype=cpu.dtype)
    mask = torch.ones_like(image)
    mask[0, 0, 1] = 0

    @torch.no_grad()
    def loss():
        return sum(.5 * (m.render(c)[0][0] - t)[v.bool()].square().mean().item()
                   for c, t, v in zip(cams, image, mask, strict=True))

    start, e, fd = loss(), 1e-5, []
    with torch.no_grad():
        for param in m.params:
            for v in param.flatten():
                old = v.item()
                v.fill_(old + e)
                plus = loss()
                v.fill_(old - e)
                fd.append((plus - loss()) / (2 * e))
                v.fill_(old)
    actual = float(m.train_step(cams, image, mask))
    ad = np.concatenate([arr(p.grad).ravel() for p in m.params])
    assert abs(actual - start) < 1e-12 and maxerr(fd, ad) < 1e-6 and min(abs(ad)) > 1e-8
    # Symmetric samples cancel all centre gradients; covariance still varies with Z.
    a = core.Model(K, seeds(1))
    cams = [Probe(i, [(-2., 0.), (2., 0.)]) for i in range(2)]
    z = a.xyz()[0, 2].item()
    dp = -(arr(a.p)[0] - [K.cx, K.cy, 0.]) * .006 / z
    dark = torch.zeros((2, 1, 2), dtype=cpu.dtype)
    a.train_step(cams, dark, torch.ones_like(dark))
    full = float(arr(a.p.grad)[0] @ dp)
    part = float(a.heat[:, :, :3].max())
    assert part < 1e-12 and abs(full) > 1e-6
    return dict(loss=start, raw12_min_abs=float(min(abs(ad))), fd_max=maxerr(fd, ad),
                symmetric_max_axis_score=part, symmetric_dloss_per_z_sigma=full)


def moving_axes():
    # Force an orientation trajectory; both radii are positive throughout.
    # Compare the actual accumulated slots with the same gradients projected
    # at the final orientation throughout. No claim that Adam generates this path.
    s = seeds(1)
    s["xyz"][0, :2] = 0.
    moving, fixed = (core.Model(K, s) for _ in range(2))
    for t in range(40):
        theta = np.deg2rad(10 * min(t, 39 - t) / 19)
        with torch.no_grad():
            moving.q[0] = torch.tensor([np.cos(theta / 2), 0., 0., np.sin(theta / 2)],
                                       dtype=cpu.dtype)
        for eye in (0, 1):
            g = torch.zeros((1, 3), dtype=cpu.dtype)
            if eye == 0 and t == 0:
                g[0, 0] = K.width / 2
            if eye == 1 and t == 19:
                g[0, 1] = K.height / 2
            for m in (moving, fixed):
                m.sensitivity(eye, g, torch.ones(1))
    assert torch.equal(moving.q, fixed.q)
    a, b = (arr(m.heat)[0, :, :3].min(0) for m in (moving, fixed))
    assert a[0] > .3 and max(b) < 1e-12
    return dict(rotating_slots=a.tolist(), final_axes_every_step=b.tolist())


def step_adam(model, zero=False):
    # Inject row-distinct gradients without a rasterizer or a fabricated loss.
    ids = torch.as_tensor(model.meta["id"], dtype=cpu.dtype)[:, None]
    for p in model.params:
        p.grad = torch.zeros_like(p) if zero else (1 + ids / 100).expand_as(p).clone()
    model.opt.step()


def history(m, window):
    """Feed prearranged radius/gradient records into the actual sensitivity loop."""
    ids = m.meta["id"]
    simultaneous = np.zeros(m.n, dtype=bool)
    for t in range(40):
        radii = []
        for eye in range(2):
            vis = np.ones(m.n, bool)
            g = np.zeros((m.n, 3))
            if window == 1:
                vis[np.isin(ids, [3, 48])] = False
                # ID 1 never has radius > 0 in both eyes at the same step.
                vis[ids == 1] = (t < 20) == (eye == 0)
                g[(ids == 1) & vis, 0] = 9 * (1 - 2 * eye)
                g[ids == 0, 0] = 2 * eye  # one-eye signal only
                g[ids == 2, 0] = 11 * (1 - eye)
                g[ids == 47, 0] = 15 * (1 - eye)
                g[np.isin(ids, [4, 5, 6]), 1] = 3
            else:
                vis[ids == 49] = False
                vis[ids == 48] = t == 0
                g[ids == 47, 0] = 15 * eye
                g[np.isin(ids, [8, 9, 10, 11, 12, 50]), 0] = 1.
            g[:, :2] *= np.array([K.width, K.height]) / 2
            radii.append(vis)
            m.sensitivity(eye, torch.tensor(g, dtype=cpu.dtype), torch.tensor(vis))
        simultaneous |= radii[0] & radii[1]
        step_adam(m, zero=True)  # keep camera and axes fixed
    return simultaneous


def lineage(m, new, t):
    ids, fresh = m.meta["id"], new.meta["id"]
    children = new.meta["born"] == t
    parents = new.meta["parent"][children]
    take = parents[::2]
    dead = np.setdiff1d(ids, np.r_[fresh, take])
    assert np.array_equal(parents, np.repeat(take, 2))
    assert len(set(fresh)) == len(fresh) and not np.intersect1d(take, fresh).size
    assert not np.intersect1d(dead, take).size
    assert len(take) == int(.12 * m.n) and len(dead) == int(.02 * m.n)
    return take, dead


def split_error(m, new, step):
    s, out = m.export(), new.export()
    take, _ = lineage(m, new, step)
    mu, cov = 0., 0.
    for parent in take:
        i = np.flatnonzero(s["id"] == parent)[0]
        j = np.flatnonzero((out["parent"] == parent) & (out["born"] == step))
        assert len(j) == 2
        c = field.covariance(out["quat"][j], out["scale"][j])
        x = out["xyz"][j].astype(float)
        u = x.mean(0)
        q = c.mean(0) + (x - u).T @ (x - u) / 2
        mu = max(mu, maxerr(u, s["xyz"][i]))
        cov = max(cov, maxerr(q, field.covariance(s["quat"], s["scale"])[i]))
    return {"mean_m": mu, "covariance_m2": cov}


def two_windows():
    summary = {}
    for arm in ("adaptive", "axis", "photo"):
        m = core.Model(K, seeds())
        simultaneous = history(m, 1)
        first_seen = arr(m.seen).copy()
        first_heat = arr(m.heat).copy()
        new, event = m.evolve(arm, 40)
        take, dead = lineage(m, new, 40)
        assert dead.tolist() == [3] and new.n == 55
        assert not new.seen.any() and not new.heat.any()
        errors = [split_error(m, new, 40)]
        rec = dict(take40=take.tolist(), prune40=dead.tolist(), events=[event], local=errors)
        summary[arm] = rec
        if arm == "adaptive":
            assert take.tolist() == [1, 4, 5, 6, 0, 2]
            assert event["positive"] == 4 and event["both"] == 6
            assert not simultaneous[1] and first_seen[1].tolist() == [20, 20]
            rec["simultaneous40"] = int(simultaneous[take].sum())
        history(new, 2)
        final, evt = new.evolve(arm, 80)
        t2, d2 = lineage(new, final, 80)
        assert final.n == 60 and d2.tolist() == [49]
        rec["events"].append(evt)
        rec["take80"], rec["prune80"] = t2.tolist(), d2.tolist()
        errors.append(split_error(new, final, 80))
        assert max(x["mean_m"] for x in errors) < 2e-6
        assert max(x["covariance_m2"] for x in errors) < 2e-9
        if arm == "adaptive":
            assert 50 in t2 and 51 not in t2 and 47 not in t2
            # Counterfactual lifetime totals for surviving roots only.
            root = new.meta["id"] < 50
            ids = new.meta["id"][root]
            v = first_seen[ids] + arr(new.seen)[root]
            h = first_heat[ids] + arr(new.heat)[root]
            quality = new.export()["alpha"][root] * (1 + v.sum(1))
            score = h[:, :, :3].min(1).max(1)
            rec["pooled_root_worst_quality_id"] = int(ids[quality.argmin()])
            rec["pooled_root_best_score_id"] = int(ids[score.argmax()])
            assert ids[quality.argmin()] == 48 and ids[score.argmax()] == 47
            # Only one of the two children of root 1 was split again.
            f = final.export()
            rows = [int(np.flatnonzero(f["id"] == 51)[0]), *np.flatnonzero(f["parent"] == 50)]
            dx = (f["xyz"][rows] - m.export()["xyz"][1]).astype(float)
            rec["three_equal_mean_shift_m"] = float(dx.mean(0)[0])
            rec["branch_weighted_mean_shift_m"] = float(np.array([.5, .25, .25]) @ dx[:, 0])
            vx = field.covariance(f["quat"][rows], f["scale"][rows])[:, 0, 0]
            for tag, w in (("equal", np.ones(3) / 3), ("branch", np.array([.5, .25, .25]))):
                var = w @ (vx + (dx[:, 0] - w @ dx[:, 0])**2)
                rec[tag + "_variance_m2"] = float(var)
            assert abs(rec["equal_variance_m2"] - 8.75e-6) < 1e-9
            assert abs(rec["branch_variance_m2"] - 9e-6) < 1e-9
            assert abs(dx.mean(0)[0] + .0005) < 1e-6
            assert abs(rec["branch_weighted_mean_shift_m"]) < 1e-6
    assert summary["photo"]["events"][0]["axes"] == [0, 0, 6]
    assert summary["axis"]["events"][0]["axes"] == [3, 3, 0]
    return summary


def adam():
    # Reference runs uninterrupted on the original 50; compare survivors by ID.
    m, reference = (core.Model(K, seeds()) for _ in range(2))
    assert [g["lr"] for g in m.opt.param_groups] == [.035, .006, .018, .04, .035]
    records = []
    for t in range(1, 82):
        # First nonzero child gradient, simultaneous zero for the root control.
        post = t in (41, 81)
        if post:
            born = m.meta["born"] == t - 1
            before = arr(m.c).copy()
            for p in m.params:
                p.grad = torch.zeros_like(p)
                p.grad[born] = 1.
            m.opt.step()
            step_adam(reference, zero=True)
            ratio = float(((before[born] - arr(m.c)[born]) / .035).mean())
            expect = .1 / (1 - .9**t) / (np.sqrt(.001 / (1 - .999**t)) + 1e-10)
            assert abs(ratio - expect) < 2e-5
            records[-1].update(child_step_over_lr=ratio, formula=float(expect))
            keep = m.meta["id"] < 50
            ids = m.meta["id"][keep]
            err = max(maxerr(arr(a)[keep], arr(b)[ids])
                      for a, b in zip(m.params, reference.params, strict=True))
            assert err == 0
            records[-1]["root_update_max_abs_error"] = err
            records[-1]["surviving_roots"] = len(ids)
            continue
        step_adam(m)
        step_adam(reference)
        if t not in (40, 80):
            continue
        m.seen.fill_(40.)
        m.heat[:, :, 0] = torch.arange(m.n, dtype=cpu.dtype)[:, None]
        new, _ = m.evolve("adaptive", t)
        lineage(m, new, t)
        retained = new.meta["born"] != t
        indices = np.searchsorted(m.meta["id"], new.meta["id"][retained])
        for old, fresh, group in zip(m.params, new.params, new.opt.param_groups, strict=True):
            assert group["params"][0] is fresh and fresh is not old
            assert np.array_equal(arr(fresh)[retained], arr(old)[indices])
            a, b = m.opt.state[old], new.opt.state[fresh]
            assert a["step"].item() == b["step"].item() == t and a["step"] is not b["step"]
            for key in ("exp_avg", "exp_avg_sq"):
                assert np.array_equal(arr(b[key])[retained], arr(a[key])[indices])
                assert not arr(b[key])[~retained].any()
        records.append(dict(at_step=t, copied=int(retained.sum()), new=int((~retained).sum())))
        m = new
    return records


def cameras():
    return [Probe(i, [(0., 0.), (1., .7), (-1., -1.), (3., -.2)]) for i in range(2)]


@torch.no_grad()
def target(m, cams):
    return torch.stack([m.render(c)[0][0] for c in cams])


def schedule():
    """Exercise train.fit, including its real checkpoint and lineage writes, on toy inputs."""
    s = seeds()
    s["xyz"][:, 0] += np.linspace(-.003, .003, 50)
    s["alpha"][:] = .05
    s["gray"][:] = np.linspace(.22, .65, 50)
    cams = cameras()
    image = arr(target(core.Model(K, s), cams))
    valid = np.ones_like(image, bool)
    records = {}
    local = ROOT / "local"
    local.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local, prefix="r345-") as work:
        for arm in train.ARMS:
            path = Path(work) / arm
            with contextlib.redirect_stdout(io.StringIO()):
                result = train.fit(K, s, cams, image, valid, arm, path)
            phases = list(result["phases"].values())
            e1, e2 = result["changes"]
            assert [e1["step"], e2["step"]] == [40, 80]
            assert [t for t, _ in result["trace"]] == [1, *range(10, 121, 10)]
            assert not any(loss for t, loss in result["trace"] if t <= 40)
            assert all(x["mse"] == 0 for x in e1["before"])
            counts = [p["shape"]["count"] for p in phases]
            steps = [p["shape"]["steps"] for p in phases]
            after = [x["mse"] for x in e1["after"]]
            if arm == "fixed":
                assert counts == [50, 50, 50] and steps == [0, 0, 0]
                assert not any(after)
            else:
                assert counts == [50, 55, 60] and steps == [0, 40, 80]
                assert e1["positive"] == 0 and e1["both"] == e1["split"] == 6
                assert min(after) > 0
                with np.load(path / "change40.npz", allow_pickle=False) as a:
                    assert a["gone"].tolist() == [0] and a["parent"][::2].tolist() == list(range(1, 7))
                with np.load(path / "change80.npz", allow_pickle=False) as a:
                    assert len(a["gone"]) == 1 and len(a["children"]) == 12
            records[arm] = dict(counts=counts, shape_steps=steps,
                                positive40=e1.get("positive"), both40=e1.get("both"),
                                mse_after40=after, trace120_pre_update=result["trace"][-1][1],
                                mse120_reloaded=[x["mse"] for x in phases[-1]["photo"]])
    return records


def limits():
    m = core.Model(K, seeds())
    with torch.no_grad():
        m.p[1, 2] = 396.
        m.p[2, 2] = 48.
        m.s[1:3, 2] = np.log(.02)
        m.s[3, 2] = -11.
        m.a.fill_(-9.)
    # Feasible parent parameters. Identical weights, no prior moments, selected z.
    for _ in range(40):
        step_adam(m, zero=True)
    m.seen.fill_(40)
    m.heat[:, :, 2] = 1.
    new, _ = m.evolve("adaptive", 40)
    children = new.meta["born"] == 40
    d = arr(new.p)[children, 2].copy()
    s = arr(new.s)[children, 2].copy()
    a = arr(new.a)[children, 0].copy()
    assert d.min() < 48 and d.max() > 396 and s.min() < -11 and a.max() < -9
    cams = cameras()
    y = target(new, cams)
    loss = float(new.train_step(cams, y, torch.ones_like(y)))
    assert loss == 0 and not any(p.grad.any() for p in new.params)
    assert new.p[:, 2].min() >= 48 and new.p[:, 2].max() <= 396
    assert new.s.min() >= -11 and new.a.min() >= -9
    change = maxerr(d, arr(new.p)[children, 2])
    # The mask of one eye is empty but both forward images are finite.
    bad = core.Model(K, seeds(1))
    y = target(bad, cams)
    valid = torch.ones_like(y)
    valid[1] = 0
    invalid = bad.train_step(cams, y, valid)
    assert not torch.isfinite(invalid) and not torch.isfinite(bad.p).all()
    try:
        bad.export()
    except ValueError:
        rejected = True
    else:
        rejected = False
    assert rejected
    return dict(child_d_px=[float(d.min()), float(d.max())], min_log_scale=float(s.min()),
                min_alpha_logit=float(a.min()), zero_gradient_d_change_px=change,
                empty_eye_nonfinite_before_export=True, empty_eye_export_rejected=rejected)


def optics():
    # Isolated screen-space Gaussian at the old peak, no low-pass term or clipping.
    parent = .65
    child = 1 - np.sqrt(1 - parent)
    together = 1 - (1 - child)**2
    apart = 1 - (1 - child * np.exp(-.5 * .5**2 / .75))**2
    assert abs(together - parent) < 1e-12 and apart < parent
    return dict(parent=parent, coincident=float(together), displaced=float(apart))


def run():
    assert __debug__, "Enable assertions"
    assert not torch.cuda.is_initialized()
    cpu.dtype = torch.float64
    results = dict(projection=projection(), crop=crop(), gradients=gradients(),
                   moving_axes=moving_axes())
    cpu.dtype = torch.float32
    results.update(two_windows=two_windows(), adam=adam(), schedule=schedule(),
                   limits=limits(), optics=optics())
    assert not torch.cuda.is_initialized()
    files = [SRC / f for f in ("field.py", "train_core.py", "train.py")]
    files += [SRC.parent / "stereo_gs" / "render41.py", HERE / "PLAN.md", Path(__file__).resolve()]
    results["sha256_utf8_lf"] = {
        p.name: hashlib.sha256(p.read_text("utf8").encode()).hexdigest() for p in files}
    results["environment"] = dict(python=sys.version.split()[0], numpy=np.__version__,
                                  scipy=train.scipy.__version__, torch=str(torch.__version__),
                                  cv2=train.cv2.__version__, cpu_threads=torch.get_num_threads())
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
