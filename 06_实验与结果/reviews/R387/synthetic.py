"""人工构造双目。核验后端、轴序、导数、数据边界和原位重启。"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"05_算法代码/ellipsoid_gs"))
import stereo78 as s
from stereo78_read import reload_pair, direct, unpack, witness

k = s.Stereo(2880, 432, 4161.221, 4161.221, 1445.077, 216.186, .176252, 1654.136)
need = s.need


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("bad input accepted")


def example(u=1428.37, v=161.24, D=450.125):
    xyz = k.eye(0).inverse(np.array([[u, v]]), np.array([D]))
    quat = Rotation.from_rotvec([.24, -.18, .35]).as_quat()[[3, 0, 1, 2]]
    return dict(xyz=xyz, quat=quat[None], scale=xyz[:, 2:]*np.array([2.1, 1.4, .83])/k.fx,
                alpha=np.array([.68]), gray=np.array([.77]), id=np.array([10]),
                parent=np.array([-1]), born=np.array([0]))


def cpu():
    test = dict(image=np.ones((1, 1)), alpha=np.ones((1, 1)), z=np.full((1, 1), 2.))
    for bad in (np.array([[np.nan]]), np.zeros((1, 1)), np.ones((2, 1))):
        reject(lambda: witness(test, dict(test, z=bad)))
    err = []
    for d in (-189., -3., 0., 240., 660.):
        src = example(D=d+k.offset)
        k.inspect(src)
        for i in (0, 1):
            x = src["xyz"][0]
            uv = np.array([1428.37-i*d, 161.24])
            p = s.render41.matrix(k.eye(i), i*k.base)[1] @ np.r_[x, 1.]
            got = (p[:2]/p[3]+1)*[1440, 216]-.5
            err.append(abs(uv-got).max())
    need(max(err) < 1.e-9, "NDC")
    for scene in (example(u=-1.), example(u=50.), example(D=1.), example(D=4100.)):
        reject(lambda: k.inspect(scene))
    reject(lambda: k.inspect(dict(example(), scale=np.zeros((1, 3)))))
    d = np.array([[500., np.nan, 400., np.nan], [np.nan]*4, [300., 200., np.nan, np.nan]])
    p = s.providers(d)
    need(d.ravel()[p["row"][0, 1]] == 400. and
         np.array_equal(p["row"][1], p["nearest"][1]), "row holes")
    reject(lambda: s.providers(np.full((1, 2), np.nan)))
    reject(lambda: s.providers(-np.ones((1, 2))))
    return float(max(err))


def probe(gs, cams, i):
    src = example()
    m = s.Model(k, src)
    screen = torch.zeros_like(m.p, requires_grad=True)
    uv = k.project(src["xyz"], i)[0]
    u, v = np.floor(uv).astype(int)+[2, 1]
    out, rad, *_ = m.render(cams[i], screen=screen)
    y = out[0, v, u]
    y.backward()
    analytic = np.r_[s.array(screen.grad)[0, :2]*[2/k.width, 2/k.height],
                     s.array(m.p.grad)[0]]
    need(bool(rad[0] > 0), "cull")
    x, y0, z = src["xyz"][0]-[k.base*i, 0., 0.]
    J = np.array([[k.fx/z, 0., -k.fx*x/z**2], [0., k.fy/z, -k.fy*y0/z**2]])
    A = J@s.covariance(src["quat"], src["scale"])[0]@J.T+.3*np.eye(2)
    r = [u, v]-uv
    expect = .68*.77*np.exp(-.5*r@np.linalg.solve(A, r))
    error = float(abs(y.item()-expect))
    need(error <= 1.e-4, "single-pixel projection")
    diffs = []
    with torch.no_grad():
        initial = m.p.clone()
        for h in (1/16, 1/32):
            numeric = []
            for axis in range(5):
                vals = []
                for sign in (-1, 1):
                    m.p.copy_(initial)
                    if axis < 2:
                        key = ("right_cx" if i else "cx") if axis == 0 else "cy"
                        cam = replace(k, **{key: getattr(k, key)+sign*h}).cameras(gs)[i]
                    else:
                        cam = cams[i]
                        m.p[0, axis-2] += sign*h
                    vals.append(m.render(cam)[0][0, v, u].item())
                numeric.append((vals[1]-vals[0])/(2*h))
            diffs.append(numeric)
            np.testing.assert_allclose(analytic, numeric, atol=2.e-4, rtol=.02)
    return dict(intensity_error=error, screen_uv_then_p=analytic.tolist(), central_differences=diffs)


def lifecycle(cams, folder):
    a = example()
    obs = np.full((2, k.height, k.width), np.nan, np.float32)
    take = np.zeros_like(obs, bool)
    take[:, 120:185, 1000:1500] = True
    obs[take] = .4
    target, mask = s.observations(k, obs, take)
    reject(lambda: s.observations(k, obs, ~take))
    reject(lambda: s.observations(k, obs, np.zeros_like(take)))
    need(torch.isfinite(target).all() and not bool(target[mask == 0].any()), "masked NaN")
    m = s.Model(k, a)
    initial = m.p.detach().clone()
    g = m.step(cams, target, mask)
    need((g[2:] > 0).all() and float(m.p[0, 2].detach()) > 396, "gradient/legacy bound")
    need((m.p-initial).abs().max() < .036, "jump")
    field, native = m.export(), m.native()
    path = folder/"scene.npz"
    np.savez(path, **field)
    np.savez(folder/"params.npz", **native)
    state, pair, info = reload_pair(path, k, cams, mask)
    with np.load(folder/"params.npz") as f:
        fresh = s.Model(k, state, dict(f.items()))
    need(not fresh.opt.state and all(p.grad is None for p in fresh.params), "Adam history")
    for i, cam in enumerate(cams):
        test = witness(pair[i], unpack(fresh.render(cam, measure=True)[0]))
        need(test["common"] > 0, "no probe")
        need(max(test[t] for t in ("max_gray", "max_alpha", "max_z_mm", "gained", "lost")) < 1.e-5,
             "restart render")
    # 图外核不应有任何颜色贡献。深度守卫独立于设备的裁剪。
    for i in (0, 1):
        scene = example(u=-120.)
        view, _ = direct(scene, cams[i], mask[i])
        need(view["mass"][0] == 0 and view["radius"][0] == 0, "offscreen")
    # 半径为正但投影落在损失外，不能计作已用。
    view, _ = direct(example(v=35.), cams[0], mask[0])
    need(view["mass"][0] == 0 and view["radius"][0] > 0, "support")
    return dict(loss_and_norms=g.tolist(), read=info)


def stress(cams):
    shape = (384, 512)
    d = np.full(shape, 440.)
    std = np.full((k.height, k.width), 128, np.uint8)
    ids = np.arange(d.size).reshape(shape)
    src = s.seed(k, (1184, 34, 1696, 418), d, std, ids)
    obs = np.full((2, k.height, k.width), .5, np.float32)
    target, mask = s.observations(k, obs, np.ones_like(obs, bool))
    m = s.Model(k, src)
    m.step(cams, target, mask)
    dst = m.export()
    for i, cam in enumerate(cams):
        _, _gap = direct(dst, cam, mask[i])
    return len(src["xyz"])


if __name__ == "__main__":
    report = dict(max_projection_px=cpu())
    gs = s.render41.load_graphdeco()
    cams = k.cameras(gs)
    report["eyes"] = [probe(gs, cams, j) for j in (0, 1)]
    with TemporaryDirectory(dir=HERE) as folder:
        report["lifecycle"] = lifecycle(cams, Path(folder))
    report["capacity"] = stress(cams)
    torch.cuda.synchronize()
    report["reserved_MiB"] = torch.cuda.max_memory_reserved()/2**20
    print(json.dumps(report, indent=2, allow_nan=False))
