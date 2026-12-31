"""R406 独立静态场验收。只做内存运算，不依赖生成、训练或读出代码。"""
import numpy as np


def _need(ok, why):
    if not ok:
        raise ValueError("R406: " + why)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _chart(k, xyz):
    x, y, z = xyz.T
    _need(np.all((z > .21) & (z < 120.)), "near/far")
    return np.column_stack((k.fx*(x/z)+k.cx, k.fy*(y/z)+k.cy, k.fx*k.base/z))


def _f32(k, data, chart):
    f = np.float32
    u, v, d = chart.astype(f).T
    z = f(k.fx*k.base)/d
    xyz = np.column_stack(((u-f(k.cx))*z/f(k.fx), (v-f(k.cy))*z/f(k.fy), z))
    q = data["quat"].astype(f)
    q /= np.sqrt(np.sum(q*q, axis=1, keepdims=True))
    s = np.log(data["scale"].astype(f))
    a = np.column_stack((data["alpha"], data["gray"])).astype(f)
    logits = np.log(a/(f(1)-a))
    _need(np.max(np.abs(s)) < 30 and np.max(np.abs(logits)) < 20, "fp32 guard")
    alpha, gray = (f(1)/(f(1)+np.exp(-logits))).T
    return {key: val.astype(float) for key, val in zip(
        ("xyz", "scale", "quat", "alpha", "gray"), (xyz, np.exp(s), q, alpha, gray),
        strict=True)}


def _space(data):
    q, s = data["quat"], data["scale"]
    norm = np.linalg.norm(q, axis=1)
    _need(np.max(np.abs(norm-1)) <= 2e-6 and np.min(s) > 0, "quaternion or scales")
    w, x, y, z = (q/norm[:, None]).T
    # 旋转矩阵按列放置空间主轴，四元数 wxyz，左相机系。
    r = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                  2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                  2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
    axes = r*s[:, None, :]
    return axes @ axes.swapaxes(1, 2)


def _spd(m, name):
    lo = float(np.linalg.eigvalsh(m).min())
    _need(np.isfinite(lo) and lo > 0, name + " SPD")
    return lo


def _inspect(k, data, seed, ref, target, stats, fp32):
    def peak(key, a, limit):
        value = float(np.max(np.abs(a)))
        _need(np.isfinite(value) and value <= limit, f"{key} {value} > {limit}")
        stats[key] = max(stats.get(key, 0.), value)

    def low(key, a):
        val = _spd(a, key)
        stats[key] = min(stats.get(key, val), val)

    cov = _space(data)
    low("min_space_m2", cov)
    x, y, z = data["xyz"].T
    center_tol, cov_tol = (5e-4, 5e-5) if fp32 else (1e-8, 1e-8)
    u, v, d = _chart(k, data["xyz"]).T
    peak("uvD_px", np.column_stack((u, v, d))-ref, center_tol)
    for key in ("alpha", "gray"):
        peak(key, data[key]-seed[key], 2e-7 if fp32 else 0.)
    j = np.zeros((len(x), 2, 3))
    j[:, 0, 0], j[:, 1, 1] = k.fx/z, k.fy/z
    j[:, 1, 2] = -k.fy*y/z**2
    margin = center_tol if fp32 else 0.
    for eye, cx in enumerate((k.cx, k.right_cx)):
        xe = x-eye*k.base
        ue = k.fx*(xe/z)+cx
        peak(f"eye{eye}_px", ue-(ref[:, 0]-eye*ref[:, 2]+(cx-k.cx)), center_tol)
        for t, c, n in ((ue, cx, k.width), (v, k.cy, k.height)):
            _need(((t >= -margin) & (t <= n-1+margin)
                   & (np.abs(t-c) <= .65*n+margin)).all(), "frustum")
        j[:, 0, 2] = -k.fx*xe/z**2
        proj = j @ cov @ j.swapaxes(1, 2)
        goal = target[:, eye]
        low(f"eye{eye}_min_px2", proj)
        err = proj-goal
        peak(f"eye{eye}_abs_px2", err, np.inf)
        peak(f"eye{eye}_scaled", err/np.maximum(1., np.abs(goal)), cov_tol)
        inv = np.linalg.inv(np.linalg.cholesky(goal))
        white = inv @ err @ inv.swapaxes(1, 2)
        peak(f"eye{eye}_white", np.linalg.eigvalsh((white+white.swapaxes(1, 2))*.5),
             5e-3 if fp32 else 1e-7)


def check(k, base, state, target):
    """核对独立基线快照与改形场。target[n,eye,:,:] 是未加滤波方差的 px²。"""
    fields = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")
    _need(set(base) == set(state) == set(fields), "eight fields")
    n = len(base["id"])
    _need(n > 0 and target.shape == (n, 2, 2, 2) and target.dtype == np.float64,
          "target shape or dtype")
    _need(np.isfinite([k.fx, k.fy, k.cx, k.cy, k.right_cx, k.base]).all()
          and min(k.width, k.height, k.fx, k.fy, k.base) > 0, "camera")
    for i, key in enumerate(fields):
        shape = (n, (3, 3, 4)[i]) if i < 3 else (n,)
        for data in (base, state):
            a = data[key]
            _need(a.shape == shape and a.dtype == (np.float64 if i < 5 else np.int64), key)
    ids = base["id"]
    _need(ids[0] >= 0 and np.all(ids[1:] > ids[:-1]) and np.all(base["parent"] == -1)
          and np.all((base["born"] == 0) | (base["born"] == 1)), "R401 roots")
    out = dict(kernels=n, old=int(np.count_nonzero(base["born"] == 0)), seed={}, fp32={})
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        for start in range(0, n, 4096):
            sl = slice(start, start+4096)
            b, a = ({key: d[key][sl] for key in fields} for d in (base, state))
            old = b["born"] == 0
            for key in fields:
                _need(np.isfinite(b[key]).all() and np.isfinite(a[key]).all(), key)
                if key in ("scale", "quat"):
                    _need(_same(a[key][old], b[key][old]), "O changed " + key)
                else:
                    _need(_same(a[key], b[key]), "changed " + key)
            _need(all(np.all((b[key] > 0) & (b[key] < 1)) for key in ("alpha", "gray")),
                  "appearance")
            _spd(_space(b), "base")
            t = target[sl]
            _need(np.isfinite(t).all() and np.max(np.abs(t-t.swapaxes(-1, -2))) <= 1e-10,
                  "target symmetry")
            _spd(t, "target")
            chart = _chart(k, b["xyz"])
            _inspect(k, a, b, chart, t, out["seed"], False)
            _inspect(k, _f32(k, a, chart), b, chart, t, out["fp32"], True)
    return out
