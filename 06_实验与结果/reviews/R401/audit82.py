"""R401 独立重载验收。仅依赖 NumPy，不读参考，不调用生成或渲染代码。

从左相机米制三轴恢复 (u,v,D) 的微分和右眼微分。D=f_x B/Z，
右眼列为 u-D+cx_R-cx_L。根的 ID 是左核心行优先槽位。
fp32 为 CPU 对首次编码、解码的算术模拟，不验证设备或优化器。
"""
import numpy as np


_FIELDS = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")
_CAMERA = ("width", "height", "fx", "fy", "cx", "cy", "base", "right_cx")
_BLOCK = 4096


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _read(path, n):
    if hasattr(path, "seek"):
        path.seek(0)
    archive = np.load(path, allow_pickle=False)
    _require(hasattr(archive, "files"), "需要八字段 npz")
    with archive as z:
        _require(len(z.files) == 8 and set(z.files) == set(_FIELDS), "八字段不全、重复或多余")
        field = {}
        for i, key in enumerate(_FIELDS):
            a = z[key]
            shape = (n, (3, 3, 4)[i]) if i < 3 else (n,)
            dtype_ok = (a.dtype.kind == "f" and a.itemsize == 8) if i < 5 else a.dtype.kind == "i"
            _require(a.shape == shape and dtype_ok and np.isfinite(a).all(), "字段 " + key)
            field[key] = a
    return field


def _camera_core(camera, core):
    _require(set(camera) == set(_CAMERA) and len(core) == 4, "相机或核心字段")
    c = tuple(camera[k] for k in _CAMERA)
    w, h, fx, fy, _, _, base, _ = c
    _require(all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                 for i in (w, h, *core)), "相机或核心整数")
    _require(np.isfinite(c).all() and min(w, h, fx, fy, base) > 0, "相机参数")
    x0, y0, x1, y1 = map(int, core)
    _require(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, "左带核心越界")
    return (int(w), int(h), *map(float, c[2:])), (x0, y0, x1, y1)


def _frustum(k, u, v, right, z):
    w, h, _, _, cx, cy, _, rcx = k
    _require(((z > .21) & (z < 120.)).all(), "近远面")
    for t, center, size in ((u, cx, w), (v, cy, h), (right, rcx, w)):
        _require(((t >= 0) & (t <= size-1) & (np.abs(t-center) <= .65*size)).all(),
                 "双眼中心越出视口或视锥")


def _chart(k, xyz):
    _, _, fx, fy, cx, cy, base, rcx = k
    x, y, z = xyz.T
    _require(np.isfinite(xyz).all() and (z > 0).all(), "三维中心")
    u, v = (x/z)*fx+cx, (y/z)*fy+cy
    right = ((x-base)/z)*fx+rcx
    _frustum(k, u, v, right, z)
    return np.column_stack((u, v, fx*base/z)), right


def _roundtrip(k, state, chart):
    """模拟 R387 的 p、q、s、a、c。中心另以导出的物理坐标复验。"""
    _, _, fx, fy, cx, cy, base, rcx = k
    u, v, d = chart.astype(np.float32).T
    q = state["quat"].astype(np.float32)
    norm = np.sqrt(np.sum(q*q, axis=1, keepdims=True))
    logs = np.log(state["scale"].astype(np.float32))
    a = np.column_stack((state["alpha"], state["gray"])).astype(np.float32)
    one = np.float32(1)
    logits = np.log(a/(one-a))
    _require(np.isfinite(q).all() and (norm > .99).all() and (np.abs(logs) < 30).all()
             and (np.abs(logits) < 20).all(), "float32 参数守卫")
    z = np.float32(fx*base)/d
    _frustum(k, u, v, u-d+np.float32(rcx-cx), z)
    xyz = np.column_stack(((u-np.float32(cx))*z/np.float32(fx),
                           (v-np.float32(cy))*z/np.float32(fy), z))
    alpha, gray = (one/(one+np.exp(-logits))).T
    return {key: val.astype(np.float64) for key, val in
            zip(_FIELDS[:5], (xyz, np.exp(logs), q/norm, alpha, gray), strict=True)}


def _axes(state):
    """按 wxyz 主动旋转。三列为各自乘标准差的空间轴，单位 m。"""
    q, scale = state["quat"], state["scale"]
    _require(np.isfinite(scale).all() and (scale > 0).all(), "三轴长度")
    norm = np.linalg.norm(q, axis=1)
    err = np.max(np.abs(norm-1))
    _require(err <= 2e-6, "四元数非单位")
    w, x, y, z = (q/norm[:, None]).T
    cross = np.zeros((len(q), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -z, y, -x
    cross = cross-cross.swapaxes(1, 2)
    R = np.eye(3)+2*(w[:, None, None]*cross+cross@cross)
    return R*scale[:, None, :], err


def _gram(a):
    return a @ a.swapaxes(1, 2)


def _expected(sx, sy, tau, slope):
    # 独立变量的单位方差经下三角变换，末行是条件均值斜率和条件残差。
    L = np.zeros((len(sx), 3, 3))
    L[:, 0, 0], L[:, 1, 1] = sx, sy
    L[:, 2, 0], L[:, 2, 1], L[:, 2, 2] = sx*slope[:, 0], sy*slope[:, 1], tau
    right = L[:, :2].copy()
    right[:, 0] -= L[:, 2]
    return _gram(L), _gram(right)


def _measure(out, k, state, target, fp32):
    limit_px, limit_cov, limit_white = ((5e-4, 5e-5, 5e-3) if fp32 else (1e-8, 1e-8, 1e-7))
    u, v, d, gray, sx, sy, tau, slope, expected, expected_r = target
    _, _, fx, fy, cx, _, base, rcx = k
    chart, right = _chart(k, state["xyz"])
    x, y, z = state["xyz"].T
    axes, q_error = _axes(state)
    eigen = np.linalg.eigvalsh(_gram(axes))
    _require(np.isfinite(eigen).all() and eigen.min() > 0, "非正定空间协方差")
    for key, values in (("eigen_m2", eigen), ("z_m", z), ("scale_m", state["scale"])):
        lo, hi = out.get(key, (np.inf, -np.inf))
        out[key] = [min(lo, float(values.min())), max(hi, float(values.max()))]

    def peak(key, values, limit):
        val = float(np.max(np.abs(values)))
        _require(np.isfinite(val) and val <= limit, f"{key} 最大误差 {val} 超限 {limit}")
        out[key] = max(out.get(key, 0.), val)

    peak("q_norm", q_error, 2e-6)
    for name, coord, goal in (("u_left_px", chart[:, 0], u), ("v_both_px", chart[:, 1], v),
                              ("D_px", chart[:, 2], d), ("u_right_px", right, u-d+(rcx-cx))):
        peak(name, coord-goal, limit_px)
    for key, goal in (("alpha", .96), ("gray", gray)):
        _require(((state[key] > 0) & (state[key] < 1)).all(), "外观参数越界")
        peak(key+"_abs", state[key]-goal, 2e-7 if fp32 else 0.)

    # 空间三轴分别投影。右眼从平移后的光心独立微分，不从左眼投影相减。
    ax, ay, az = axes.transpose(1, 0, 2)
    du = (fx/z)[:, None]*(ax-(x/z)[:, None]*az)
    dv = (fy/z)[:, None]*(ay-(y/z)[:, None]*az)
    dd = -(fx*base/z**2)[:, None]*az
    dr = (fx/z)[:, None]*(ax-((x-base)/z)[:, None]*az)
    for key, factors, goal in (("uvD", (du, dv, dd), expected),
                               ("right", (dr, dv), expected_r)):
        error = _gram(np.stack(factors, axis=1))-goal
        peak(key+"_cov_abs_px2", error, np.inf)
        peak(key+"_cov_scaled", error/np.maximum(1., np.abs(goal)), limit_cov)
    # 先作用于三轴再取 Gram，避免舒尔补相消掩盖极窄的条件残差。
    residual = dd-slope[:, :1]*du-slope[:, 1:]*dv
    white = np.stack((du/sx[:, None], dv/sy[:, None], residual/tau[:, None]), axis=1)
    peak("white_abs", _gram(white)-np.eye(3), limit_white)
    return chart


def audit(path, camera, core, direct, old, gray8, sx, sy, tau, slope):
    """读取单个八字段场，逐核验收并返回 JSON 可写摘要，失败抛 ValueError。

    holes 为原空白 H 总量，new 为其中有答数，rejected 为其中仍留空数。
    只在 direct 有答处使用宽度和斜率。两眼共用 v；不核渲染或几何精度。
    """
    k, (x0, y0, x1, y1) = _camera_core(camera, core)
    shape = (y1-y0, x1-x0)
    _require(gray8.shape == (k[1], k[0]) and gray8.dtype == np.uint8, "灰度带")
    for a in (direct, old, sx, sy, tau):
        _require(a.shape == shape and a.dtype.kind in "iuf", "核心二维数组")
    _require(slope.shape == (*shape, 2) and slope.dtype.kind in "iuf", "条件斜率数组")
    valid, prior = np.isfinite(direct), np.isfinite(old)
    _require(not np.isinf(direct).any() and not np.isinf(old).any()
             and (direct[valid] > 0).all() and np.array_equal(direct[prior], old[prior]),
             "视差非法或 O 改动")
    ids = np.flatnonzero(valid).astype(np.int64, copy=False)
    n, old_count = len(ids), int(prior.sum())
    _require(n > 0, "空场")
    field = _read(path, n)
    _require(np.array_equal(field["id"], ids) and (field["parent"] == -1).all()
             and np.array_equal(field["born"], ~prior[valid]), "槽位或谱系")
    result = dict(slots=int(valid.size), kernels=n, old=old_count, new=n-old_count,
                  holes=int(valid.size-old_count), rejected=int(valid.size-n), seed={}, fp32={})
    for start in range(0, n, _BLOCK):
        part = slice(start, start+_BLOCK)
        row, col = np.divmod(ids[part], np.int64(shape[1]))
        u, v = col+x0, row+y0
        gray = (gray8[v, u].astype(float)+.5)/256.
        d, wx, wy, t, g = (a[row, col].astype(float) for a in (direct, sx, sy, tau, slope))
        _require(all(np.isfinite(a).all() and (a > 0).all() for a in (wx, wy, t))
                 and (np.abs(g) <= .65).all(), "有答处宽度或斜率")
        state = {key: field[key][part] for key in _FIELDS[:5]}
        phase = "seed"
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                target = (u, v, d, gray, wx, wy, t, g, *_expected(wx, wy, t, g))
                chart = _measure(result[phase], k, state, target, False)
                phase = "fp32"
                _measure(result[phase], k, _roundtrip(k, state, chart), target, True)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"{phase} 核序号从 {start} 开始的块未通过，{exc}") from exc
    return result
