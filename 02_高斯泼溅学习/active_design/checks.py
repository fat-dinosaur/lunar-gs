"""解析反例、数值积分、干扰与求解器交叉核验。无训练、无外部输入。"""

import argparse
import json
from pathlib import Path

from experiment import HERE, output, prepare_output, public_prior

import numpy as np
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from ranking import closest, crop, grid, project, select, tangents, templates
from synthetic import bank, render, scene

CONFIG = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
PRIOR = public_prior(CONFIG)


def cancellation():
    """严格同貌的平地与坑。大角度相消，较小角度叠加。"""
    w, beta = 4., 0.5
    camera = np.array([[0.8, 0.], [-0.6, 0.]])
    suns = np.array([[0.4, 0.], [0.4, 0.]])
    x, y = grid(12)

    def appearance(u, v):
        return 0.60 * np.exp(-0.5*beta*(u*u + v*v) / w**2)

    def model(a):
        return render(appearance, 12, np.array([[0., 0., w, w]]), a, camera,
                      np.zeros(2), suns)[:, 0]

    ref = appearance(x, y)
    f = np.exp(-0.5*(x*x+y*y)/w**2)
    light = -0.4 * ref*f*x/w**2
    expected = (beta*camera[:, 0:1]-suns[:, 0:1])*(ref*f*x/w**2).ravel()
    h = 1e-4
    err = np.max(abs((model(h) - model(-h))/(2*h) - expected))
    assert err < 1e-9
    # 验证独立构造的首图在两假设下相同。
    first = render(appearance, 12, np.array([[0., 0., w, w]]), 0.16,
                   np.zeros((1, 2)), np.zeros(2), np.zeros((1, 2)))
    assert np.max(abs(first - ref.ravel())) < 1e-14
    rows = []
    last = None
    for a in [0.16, 0.08, 0.04, 0.02, 0.01]:
        norm = np.linalg.norm(model(a) - ref.ravel(), axis=1)
        for i in range(2):
            rows.append(dict(depth_m=a, tx=camera[i, 0], dsx=suns[i, 0],
                             geom_norm=np.linalg.norm(expected[i]-light.ravel()),
                             light_norm=np.linalg.norm(light),
                             joint_norm=np.linalg.norm(expected[i]),
                             finite_norm=norm[i], order="" if last is None else
                             np.log2(last[i]/norm[i])))
        last = norm
    assert abs(rows[-2]["order"] - 2) < 0.001 and abs(rows[-1]["order"] - 1) < 0.001
    # 用拆分后同分布的带噪首图验算选择。选片器只收到默认模板族。
    rng = np.random.default_rng(42)
    guide = appearance(*grid(16)) + np.sqrt(2)*CONFIG["sigma_ref"]*rng.normal(size=(33, 33))
    picks = select(guide, camera, suns, True, PRIOR).choices()
    assert picks["angle"] == picks["texture"] == 0 and picks["hull"] == 1
    return rows, err, picks


def crossed():
    """对文中两个候选方向的不等式做二维复合梯形求积。"""
    r, t, s, w = 3., 0.6, 0.45, 4.
    radius_min = 3.5
    m = s / (t*w**2)
    f_min = np.exp(-((r+2)**2+r**2) / (2*radius_min**2))
    F_min = 0.43*np.exp(-m*r*r)
    # 各分量对数梯度的极差上界及混合后统一的对数曲率下界。
    spread = 4/3.5**2 + r*(1/3.5**2 - 1/4.5**2)
    kappa = 1/4.5**2 - spread**2/4
    bound = F_min*f_min*s*kappa*(16*r*r/9)/np.sqrt(128/45)
    rows = []
    for n in [33, 65, 129]:
        x, y = (v.reshape(-1, 1) for v in np.meshgrid(*[np.linspace(-r, r, n)]*2))
        weights = np.ones(n)
        weights[[0, -1]] = 0.5
        root = np.sqrt(np.outer(weights, weights)).reshape(-1, 1)*(2*r/(n-1))
        # 使第一候选在中心模板上精确相消。
        level = 0.43*np.exp(m*x*y)
        gx, gy = m*y*level, m*x*level
        cx, cy, width, _ = bank(CONFIG).T
        f = np.exp(-0.5*((x-cx)**2 + (y-cy)**2)/width**2)
        fx, fy = -f*(x-cx)/width**2, -f*(y-cy)/width**2
        first = -t*f*gx - s*level*fy
        for mode, sign in (("cross", 1), ("compatible", -1)):
            second = -t*f*gy + sign*s*level*fx
            jac = np.stack((first*root, second*root))
            d, _ = closest(jac.transpose(0, 2, 1) @ jac)
            assert d[0] < 1e-10 and (d[1] >= bound > 0 if sign == 1 else d[1] < 1e-10)
            rows.append(dict(n=n, mode=mode, kappa=kappa, F_min=F_min, f_min=f_min,
                             raw_first=d[0], raw_second=d[1], lower=bound if sign == 1 else 0.))
    return rows


def identities():
    # 先消除逐像素未知均值与直接作差在高斯模型下等价。
    a, b = np.array([0.37, 0.58]), np.array([0.46, 0.51])
    v0, v1 = 2*CONFIG["sigma_ref"]**2, CONFIG["sigma_new"]**2
    fitted = (v1*a+v0*b)/(v0+v1)
    np.testing.assert_allclose((a-fitted)**2/v0+(b-fitted)**2/v1, (b-a)**2/(v0+v1))
    # 单个模板的大响应并不保证混合后仍有信号。核验秩亏与凸包内部解。
    z = np.array([[[1., -1., 1.], [0., 0., 0.]],
                  [[1., 0., 1.], [0., 1., 1.]]])
    d, w = closest(z.transpose(0, 2, 1) @ z)
    np.testing.assert_allclose(d, [0., 1/np.sqrt(2)], atol=1e-10)
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-10)
    # 正下视、改光。当 F 是 f 的指数函数，照明切向可被横向配准吞掉。
    x, y = grid(12)
    f = np.exp(-(x*x + y*y)/32)
    F = 0.25*np.exp(0.5*f)
    gx, gy = -f*x/16, -f*y/16
    light = (F*gx*.4).reshape(-1, 1)
    B = np.stack((F*gx*.5, F*gy*.5), axis=-1).reshape(-1, 2)
    assert np.linalg.norm(light) > 0.1
    assert np.linalg.norm(project(light, B)) < 1e-12
    # 任意空间不变亮度，同一光照下即使斜视，全部五个坑也能被平地精确复制。
    s = scene(CONFIG, 3)
    constant = lambda a, b: 0.43+np.zeros_like(a)
    out = render(constant, 12, bank(CONFIG), 0.16, s.cameras,
                 np.array(CONFIG["reference_sun"]), s.sun_delta*0, s.pose)
    assert np.max(abs(out-0.43)) < 1e-14
    # 用非零参考太阳及二维斜向纹理，交叉核验全部 6×5 组导数的符号。
    def stripes(u, v):
        return 0.42 + 0.12*np.sin(0.37*u - 0.23*v)

    def image(depth):
        return render(stripes, 12, bank(CONFIG), depth, s.cameras,
                      np.array(CONFIG["reference_sun"]), s.sun_delta)

    f, fx, fy = templates(PRIOR)
    tx, ty = s.cameras.T[:, :, None, None]
    sx, sy = s.sun_delta.T[:, :, None, None]
    grad = (0.12*np.cos(0.37*x - 0.23*y)).ravel()
    exact = (-f.T*grad*(0.37*tx-0.23*ty)
             + stripes(x, y).ravel()*(sx*fx.T+sy*fy.T))
    h = 1e-4
    np.testing.assert_allclose((image(h)-image(-h))/(2*h), exact, atol=1e-9, rtol=0.)
    # 选片只取决于可见输入，候选顺序置换只置换分数，干扰投影后验证正交。
    rule = select(s.guide, s.cameras, s.sun_delta, True, PRIOR)
    rev = select(s.guide, s.cameras[::-1], s.sun_delta[::-1], True, PRIOR)
    for key in rule.scores:
        np.testing.assert_allclose(rule.scores[key], rev.scores[key][::-1], atol=1e-10)
    comp, _, basis = tangents(s.guide, PRIOR)
    assert np.max(abs(rule.filters @ basis)) < 1e-9
    assert np.max(abs(rule.protected_filters @ basis)) < 1e-9
    _, _, lx, ly = np.split(comp, 4, axis=1)
    for v, (sx, sy) in zip(rule.protected_filters, s.sun_delta):
        assert np.max(abs(v @ (lx*sx+ly*sy))) < 1e-9
    assert np.all(rule.scores["guarded"] <= rule.scores["hull"]+1e-9)
    assert np.all(rule.scores["hull"] <= rule.scores["vertices"]+1e-9)
    assert np.all(rule.scores["hull"] <= rule.scores["no_pose"]+1e-9)
    try:
        prepare_output(HERE.parent)
    except ValueError:
        pass
    else:
        raise AssertionError("output guard")


def null_audit():
    """单独检查同光条件下的直接抽样误报，保留原批次及后续不交叠的编号。"""
    c = CONFIG
    sigma = np.sqrt(2*c["sigma_ref"]**2 + c["sigma_new"]**2)
    threshold = ndtri(1 - c["alpha"])
    rows = []
    for start, n in [(0, c["trials"]), (c["trials"], 4096)]:
        probs, hits = [], 0
        for i in range(start, start + n):
            s = scene(c, i)
            rule = select(s.guide, s.cameras, s.sun_delta*0, True, PRIOR)
            k = rule.choices()["hull"]
            v = rule.filters[k]
            flat = render(s.appearance, c["grid_half_m"], bank(c)[:1], 0.,
                          s.cameras[k:k+1], np.array(c["reference_sun"]),
                          s.sun_delta[k:k+1]*0, s.pose)
            mean = s.offset + s.gain*flat.ravel()
            clean = s.appearance(*grid(c["grid_half_m"])).ravel()
            anchor = crop(s.anchor, c["pad_m"]).ravel()
            probs.append(ndtr(v @ (mean - clean)/sigma - threshold))
            hits += int(v @ (mean + s.future_noise[k] - anchor) > sigma*threshold)
        rows.append(dict(start=start, trials=n, expected=np.mean(probs),
                         hits=hits, direct=hits/n,
                         direct_se=np.sqrt(np.sum(np.array(probs)*(1-np.array(probs))))/n))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dest = prepare_output(args.out)
    with threadpool_limits(limits=1):
        identities()
        rows, error, picks = cancellation()
        output(dest / "cancellation.csv", rows)
        output(dest / "crossed.csv", crossed())
        print("Derivative maximum absolute error", error, "choices", picks, flush=True)
        output(dest / "null_audit.csv", null_audit())
        print("checks passed")


if __name__ == "__main__":
    main()
