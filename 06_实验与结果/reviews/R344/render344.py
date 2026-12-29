"""R344 固定 E062 末帧，CPU 合成。此进程只读三维场、原左眼视图与封存清单。"""
from pathlib import Path
import argparse
import hashlib
import io
import json

import numpy as np


HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / "records" / "E062" / "predictions.json"
EXPECTED = "4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791"
H, W, T = 385, 1281, 16
F, B = 2073.606492738691, .30156027102057065
PP = np.array([640.2096481323242, 192.08238983154297])
DIMS = np.array([W, H])
LEFT = ("center", "lambda0", "lambda03", "resort")
AUX = "proxy"


def need(test, label):
    if not test:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_hash(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def write_json(path, data):
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(text)


def arrays(file, signature, fields):
    raw = file.read_bytes()
    need(digest(raw) == signature, "输入散列不符")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {k: data[k].astype(float) for k in fields}


def covariance(quat, scale):
    """标量在前，旋转矩阵每一列对应一条半轴。"""
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    need(np.all(abs(norm-1) < 2.e-6) and np.all(scale > 0), "姿态或三轴无效")
    w, x, y, z = (quat/norm).T
    r = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                  2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                  2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1)
    a = r.reshape(-1, 3, 3)*scale[:, None, :]
    return a @ a.swapaxes(1, 2)


def jacobian(slope, z):
    j = np.zeros((len(z), 2, 3))
    j[:, 0, 0] = j[:, 1, 1] = F/z
    j[:, :, 2] = -slope*(F/z)[:, None]
    return j


def conditional(s, b, zz):
    """s 的单位是 px²，b 是 m·px，返回两个 m/px 斜率及 λ0 条件方差。"""
    def gain(lam):
        return np.linalg.solve(s+lam*np.eye(2), b[..., None])[..., 0]
    g0 = gain(0.)
    v = zz-np.sum(g0*b, axis=1)
    need(np.all(v >= -1.e-12*zz), "条件方差显著为负")
    return g0, gain(.3), np.maximum(0., v)


def project(xyz, cov, right):
    pos = xyz - np.array([B if right else 0., 0., 0.])
    z = pos[:, 2]
    need(np.all(z > .2), "输入超出近裁面约定")
    slope = pos[:, :2]/z[:, None]
    uv = PP+F*slope
    j = jacobian(slope, z)
    s = j @ cov @ j.swapaxes(1, 2)
    b = (j @ cov[:, :, 2:3])[..., 0]
    g0, g03, v = conditional(s, b, cov[:, 2, 2])

    # DGR 齐次分母和半像元中心。标定主点的偏移在齐次除法之前加入。
    mid = (DIMS-1)/2
    center = mid+(pos[:, :2]*F+(PP-mid)*z[:, None])/(z[:, None]+1.e-7)
    cap = 1.3*DIMS/(2*F)
    clipped = np.clip(slope, -cap, cap)
    j_screen = jacobian(clipped, z)
    screen = j_screen @ cov @ j_screen.swapaxes(1, 2)+.3*np.eye(2)
    avg = np.trace(screen, axis1=1, axis2=2)/2
    diff = np.maximum(.1, avg**2-np.linalg.det(screen))
    radius = np.ceil(3*np.sqrt(avg+np.sqrt(diff)))
    grid = (DIMS+T-1)//T
    lo = np.clip(np.trunc((center-radius[:, None])/T), 0, grid).astype(int)
    hi = np.clip(np.trunc((center+radius[:, None]+T-1)/T), 0, grid).astype(int)
    return dict(uv=uv, center=center, inv=np.linalg.inv(screen), z=z, g0=g0, g03=g03,
                v=v, lo=lo, hi=hi, grid=grid, clipped=int(np.any(slope != clipped, axis=1).sum()))


def screen_alpha(inv, dx, dy, opacity):
    power = -.5*(dx**2*inv[:, 0, 0, None]+dy**2*inv[:, 1, 1, None])
    power -= dx*dy*inv[:, 0, 1, None]
    a = np.minimum(.99, np.exp(power)*opacity[:, None])
    a[(power > 0) | (a < 1/255.)] = 0.
    return a


def composite(a):
    """输入按近至远排列的单核 α。首次触发早停的核也舍弃。"""
    remaining = np.cumprod(1.-a, axis=0)
    weight = a.copy()
    weight[1:] *= remaining[:-1]
    weight[remaining < 1.e-4] = 0.
    return weight, weight.sum(axis=0)


def normalize(numerator, alpha):
    return np.divide(numerator, alpha, where=alpha > 1.e-6, out=np.zeros_like(alpha))


def reordered(a, m, gray):
    order = np.argsort(m, axis=0, kind="stable")
    a_new = np.take_along_axis(a, order, axis=0)
    wt, alpha = composite(a_new)
    depth = normalize((wt*np.take_along_axis(m, order, axis=0)).sum(axis=0), alpha)
    return depth, alpha, (wt*gray[order]).sum(axis=0), (wt > 0).sum(axis=0)


def tile(pr, index, px, py, opacity, gray, right):
    center, uv, z = (pr[k][index] for k in ("center", "uv", "z"))
    a = screen_alpha(pr["inv"][index], px-center[:, 0, None], py-center[:, 1, None],
                     opacity[index])
    wt, alpha = composite(a)
    dx, dy = px-uv[:, 0, None], py-uv[:, 1, None]

    def local(gain):
        g = pr[gain][index]
        return z[:, None]+g[:, 0, None]*dx+g[:, 1, None]*dy

    m = local("g0")
    depth = normalize((wt*m).sum(axis=0), alpha)
    stats = {"active": int(np.count_nonzero(a)),
             "lambda0_at_or_behind_near": int(np.count_nonzero((m <= .2) & (a > 0)))}
    if right:
        return (depth, alpha), stats

    m03 = local("g03")
    gray_i = gray[index]
    image = (wt*gray_i[:, None]).sum(axis=0)
    base = normalize((wt*z[:, None]).sum(axis=0), alpha)
    ridge = normalize((wt*m03).sum(axis=0), alpha)
    var = pr["v"][index, None]+(m-depth)**2
    sigma = np.sqrt(normalize((wt*var).sum(axis=0), alpha))
    new_z, new_a, new_image, new_count = reordered(a, m, gray_i)
    frontier = np.maximum.accumulate(np.where(a > 0, m, -np.inf), axis=0)
    stats.update(lambda03_at_or_behind_near=int(np.count_nonzero((m03 <= .2) & (a > 0))),
                 order_changed=int(np.any((m < frontier) & (a > 0), axis=0).sum()),
                 count_changed=int(np.count_nonzero((wt > 0).sum(axis=0) != new_count)),
                 stopped=int(np.count_nonzero(np.any((a > 0) & (wt == 0), axis=0))))
    return (depth, alpha, image, base, ridge, sigma, new_z, new_a, new_image), stats


def render(state, right):
    xyz = state["xyz"]
    pr = project(xyz, covariance(state["quat"], state["scale"]), right)
    order = np.argsort(pr["z"], kind="stable")
    lo, hi = pr["lo"], pr["hi"]
    stats = {"jacobian_clipped": pr["clipped"], "kernels": len(xyz),
             "tile_visible": int(np.all(hi > lo, axis=1).sum())}
    canvas = np.zeros((2 if right else 9, H, W))
    nx, ny = pr["grid"]
    for ty in range(ny):
        row = order[(lo[order, 1] <= ty) & (hi[order, 1] > ty)]
        iy = ty*T
        for tx in range(nx):
            idx = row[(lo[row, 0] <= tx) & (hi[row, 0] > tx)]
            if not len(idx):
                continue
            ix = tx*T
            target = canvas[:, iy:iy+T, ix:ix+T]
            yy, xx = np.indices(target.shape[1:]).reshape(2, -1)
            outputs, counts = tile(pr, idx, xx+ix, yy+iy, state["alpha"], state["gray"], right)
            target[:] = np.stack(outputs).reshape(target.shape)
            for key, value in counts.items():
                stats[key] = stats.get(key, 0)+value
    need(np.isfinite(canvas).all(), "非有限渲染")
    need(np.all((canvas[1] >= 0) & (canvas[1] <= 1)), "覆盖越界")
    if right:
        return {"right_z": canvas[0], "right_alpha": canvas[1]}, stats
    z, alpha, image, base, ridge, sigma, new_z, new_a, new_image = canvas
    need(np.all((new_a >= 0) & (new_a <= 1)), "换序覆盖越界")
    shared = dict(image=image, alpha=alpha)
    return dict(center=dict(z=base, **shared), lambda0=dict(z=z, **shared),
                lambda03=dict(z=ridge, **shared), resort=dict(z=new_z, alpha=new_a, image=new_image),
                proxy=dict(sigma=sigma)), stats


def difference(one, two):
    err = abs(one-two)
    support = np.quantile(err, [.5, .99])
    return dict(mae=float(err.mean()), p50=float(support[0]), p99=float(support[1]),
                maximum=float(err.max()), gt_1e_9=int((err > 1.e-9).sum()))


def compare(first, second):
    a, b = first["alpha"], second["alpha"]
    common = (a > 0) & (b > 0)
    return dict(pixels=a.size, common=int(common.sum()),
                support_xor=int(((a > 0) != (b > 0)).sum()),
                half_xor=int(((a >= .5) != (b >= .5)).sum()),
                alpha=difference(a, b), image=difference(first["image"], second["image"]),
                z_mm=difference(first["z"][common]*1000., second["z"][common]*1000.))


def reload_pass(report):
    return (report["z_mm"]["mae"] <= .05 and report["alpha"]["mae"] <= .0001 and
            report["image"]["mae"] <= .0001 and report["support_xor"] <= .0001*report["pixels"])


def run(folder, output):
    need(not output.exists(), "请使用新的本机输出目录")
    raw = RECORD.read_bytes()
    need(digest(raw.replace(b"\r\n", b"\n")) == EXPECTED, "E062 清单变更")
    manifest = json.loads(raw)
    need(manifest["config"]["camera"] == dict(base=B, width=W, height=H, fx=F, fy=F,
                                              cx=PP[0], cy=PP[1]), "投影参数变更")
    sealed = {k: manifest["files"]["adaptive/"+k] for k in ("final.npz", "final_view.npz")}
    state = arrays(folder/"final.npz", sealed["final.npz"], ("xyz", "quat", "scale", "alpha", "gray"))
    old = arrays(folder/"final_view.npz", sealed["final_view.npz"], ("image", "alpha", "z"))
    need(len(state["xyz"]) == 49018 and all(np.isfinite(a).all() for a in state.values()), "场变更")
    data, left_stats = render(state, False)
    right, right_stats = render(state, True)
    data[AUX].update(right)
    reload = compare(data["center"], old)
    report = dict(role="T11_A_30_E062_adaptive_development", inputs=sealed, manifest=EXPECTED,
                  numpy=np.__version__, code=code_hash(Path(__file__)), plan=code_hash(HERE/"PLAN.md"),
                  template=code_hash(HERE.parent/"R330"/"project.py"),
                  left=left_stats, right=right_stats, cpu_vs_archived=reload,
                  reload_pass=reload_pass(reload), resort_vs_lambda0=compare(data["resort"], data["lambda0"]))
    output.mkdir(parents=True)
    signatures = {}
    for name, fields in data.items():
        path = output/(name+".npz")
        with path.open("xb") as f:
            np.savez(f, **fields)
        signatures[name] = digest(path.read_bytes())
    write_json(output/"seal.json", dict(predictions=signatures, **report))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.adaptive, args.output)
