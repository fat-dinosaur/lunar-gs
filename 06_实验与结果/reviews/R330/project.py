"""CPU 独立双眼投影。对本次 PINHOLE 和轴平行位姿重算覆盖、逆深度与轴深。"""
from pathlib import Path
import json
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, SAVES, need, sha, write
from field import decode, read_ply

F = 2073.606492738691
W, H = 1281, 385
B = .30156027102057065
TILE = 16


def project(ply, right, degree):
    # 上游居中相机。此处以双精度几何直接从 PLY 重建切平面协方差。
    xyz, _, _, cov, opacity, coeff = decode(read_ply(ply))
    view = xyz - [float(np.float32(B)) if right else 0., 0., 0.]
    z = view[:, 2]
    need((z > .2).all() and degree in (0, 1), "scope")
    dims = np.array([W, H])
    center = view[:, :2]*F/(z[:, None]+1e-7)+(dims-1)/2
    cap = 1.3*dims/(2*F)
    slope = np.clip(view[:, :2]/z[:, None], -cap, cap)
    jac = np.zeros((len(z), 2, 3))
    jac[:, 0, 0] = jac[:, 1, 1] = F/z
    jac[:, :, 2] = -slope*(F/z)[:, None]
    image_cov = jac @ cov @ jac.transpose(0, 2, 1)+.3*np.eye(2)
    conic = np.linalg.inv(image_cov)
    avg = np.trace(image_cov, axis1=1, axis2=2)/2
    radius = np.ceil(3*np.sqrt(avg+np.sqrt(np.maximum(.1, avg**2-np.linalg.det(image_cov)))))
    lo = np.clip(np.trunc((center-radius[:, None])/TILE), 0, (dims+TILE-1)//TILE).astype(int)
    hi = np.clip(np.trunc((center+radius[:, None]+TILE-1)/TILE), 0, (dims+TILE-1)//TILE).astype(int)
    rgb = .5+.28209479177387814*coeff[:, :, 0]
    if degree == 1:
        x, y, zz = (view/np.linalg.norm(view, axis=1, keepdims=True)).T
        rgb += .4886025119029199*(coeff[:, :, 2]*zz[:, None] -
                                   coeff[:, :, 1]*y[:, None] - coeff[:, :, 3]*x[:, None])
    # 单核只截负色；上界留到整图合成以后。
    values = np.column_stack([np.ones_like(z), 1/z, z, np.maximum(rgb, 0.)])
    order = np.argsort(z, kind="stable")
    canvas = np.zeros((H, W, values.shape[1]))
    for ty in range((H+TILE-1)//TILE):
        strip = order[(lo[order, 1] <= ty) & (hi[order, 1] > ty)]
        iy = ty*TILE
        for tx in range((W+TILE-1)//TILE):
            select = strip[(lo[strip, 0] <= tx) & (hi[strip, 0] > tx)]
            if not len(select):
                continue
            ix = tx*TILE
            out = canvas[iy:iy+TILE, ix:ix+TILE]
            y, x = np.indices(out.shape[:2]).reshape(2, -1)
            dx = x+ix-center[select, 0, None]
            dy = y+iy-center[select, 1, None]
            inv = conic[select]
            power = -.5*(dx**2*inv[:, 0, 0, None]+dy**2*inv[:, 1, 1, None])
            power -= dx*dy*inv[:, 0, 1, None]
            a = np.minimum(.99, np.exp(power)*opacity[select, None])
            a[(a < 1/255.) | (power > 0)] = 0.
            remaining = np.cumprod(1-a, axis=0)
            a[1:] *= remaining[:-1]
            a[remaining < 1e-4] = 0.  # 首个将透过率压到阈值以下的核也不计
            out[:] = (a.T@values[select]).reshape(out.shape)
    return canvas, int(np.all(hi > lo, axis=1).sum()), int(np.any(rgb > 1., axis=1).sum())


def view_record(model, step, eye, rec):
    ply = model/f"point_cloud/iteration_{step}/point_cloud.ply"
    need(sha(ply) == rec["ply"], "source PLY")
    cube, count, high = project(ply, eye == "right", rec["sh"])
    alpha, inv, weighted = cube[:, :, :3].transpose(2, 0, 1)
    support = alpha > 0
    need(np.isfinite(cube).all() and alpha.max() < 1+1e-12 and
         np.array_equal(support, inv > 0), "weights")
    depth = np.divide(alpha, inv, out=np.full_like(inv, np.nan), where=support)
    mean = np.divide(weighted, alpha, out=np.full_like(inv, np.nan), where=support)
    need((depth[support] > 0).all() and (depth[support] <= mean[support]+1.e-10).all(), "depth order")
    rendered = np.clip(cube[:, :, 3:], 0., 1.)
    ref = np.load(model/f"render_{step}_{eye}.npy", allow_pickle=False)
    err = abs(rendered - ref.transpose(1, 2, 0))
    fname = model/f"cpu_projection_{step}_{eye}.npz"
    data = {k: v.astype(np.float32) for k, v in
            dict(alpha=alpha, invdepth=inv, depth_m=depth, mean_m=mean).items()}
    if not fname.exists():
        with fname.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(fname, allow_pickle=False) as f:
        need(all(np.array_equal(f[k], a, equal_nan=True) for k, a in data.items()), "projection drift")
    return dict(file=fname.name, sha256=sha(fname), pixels=H*W, support=int(support.sum()),
                alpha_min_median_max=np.quantile(alpha, [0., .5, 1.]).tolist(),
                depth_min_median_max_m=np.quantile(depth[support], [0., .5, 1.]).tolist(),
                mean_minus_harmonic_m=float((mean-depth)[support].mean()),
                positive_tiles=count, above_one_primitives=high,
                rgb_check_mae=float(err.mean()), rgb_check_max=float(err.max()),
                pixels_above_1dn=int((err.max(axis=-1) > 1/255.).sum()))


def main(name):
    need(re.fullmatch("[a-z][a-z0-9_-]{0,20}", name), "name")
    model = BASE/name
    report = json.loads((model/"report.json").read_bytes())
    results = {}
    for k in reversed(SAVES):
        results[k] = {}
        for eye in ("left", "right"):
            t = time.perf_counter()
            result = view_record(model, k, eye, report["train"]["snapshots"][str(k)])
            results[k][eye] = result
            print(k, eye, round(time.perf_counter()-t, 2), result, flush=True)
    write(model/"cpu_projection.json", results)


if __name__ == "__main__":
    main(sys.argv[1])
