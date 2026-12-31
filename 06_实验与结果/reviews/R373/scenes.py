"""预登记的人工提议和校正图对。所有方法共享同一输入，真值只交给审计器。"""
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_算法代码" / "ellipsoid_gs"))
import coupled77 as joint
import coupled77_linear as linear
import recenter76 as r76
from field import Rig, validate

RIG = Rig(152, 56, 400., 380., 75.5, 27.5, .30)


def make(uv, z, alpha=.76, sigma=2.5, slope=(.08, -.05), thickness=.35):
    """从局部正定的 (u,v,d) 协方差构造物方轴，不使用估计器。"""
    z = np.asarray(z, dtype=float)
    n = len(z)
    d = RIG.fx*RIG.base/z
    xyz = RIG.inverse(np.asarray(uv, dtype=float), d)
    inv = np.zeros((n, 3, 3))
    inv[:, 0, 0], inv[:, 1, 1] = z/RIG.fx, z/RIG.fy
    inv[:, :, 2] = -xyz/d[:, None]
    L = np.zeros_like(inv)
    L[:, 0, 0], L[:, 1, 1] = sigma, np.asarray(sigma)*.90
    L[:, 2, 0:2] = np.asarray(slope)*np.asarray(sigma).reshape(-1, 1)*[1., .90]
    L[:, 2, 2] = thickness
    rot, axes, _ = np.linalg.svd(inv @ L)
    rot[:, :, 2] *= np.sign(np.linalg.det(rot))[:, None]
    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    state = dict(xyz=xyz, scale=axes, quat=q, alpha=np.broadcast_to(alpha, (n,)).astype(float),
                 gray=np.linspace(.2, .8, n), id=np.arange(n, dtype=np.int64),
                 parent=np.full(n, -1, np.int64), born=np.zeros(n, np.int64))
    validate(state)
    return state


def shifted(state, x):
    z = state["xyz"][:, 2]
    return r76.transport(RIG, state, RIG.fx*RIG.base*(1/(z+x)-1/z))


def photo_case(uv):
    state = make(uv, np.full(len(uv), 2.), slope=(0., 0.))
    y, x = np.indices((RIG.height, RIG.width), dtype=float)

    def texture(a):
        return .48+.18*np.sin(.47*a+.15*y)+.13*np.cos(.26*a-.27*y)+.09*np.sin(.86*a+.1*y)

    left, right = texture(x), texture(x+58)
    raw = r76.relocate(RIG, state, left, right, mode="volume")
    h = joint.from_disparity(RIG, state, raw.delta_px)
    return (state, h, (raw.reason == "move").astype(float),
            np.full(len(uv), RIG.fx*RIG.base/58-2.), raw.counters)


def cases():
    y, x = np.indices((3, 5))
    uv = np.column_stack((84+8*x.ravel(), 20+8*y.ravel()))
    scene = make(uv, (1.89+.009*x+.004*y).ravel())
    h = (.06+.03*(-1.)**(x+y)).ravel()
    w = np.ones_like(h)
    yield "common_bias", (scene, h, w, .06*w, {})
    yield "necessary_step", (scene, h, w, h.copy(), {})
    yield "coherent_error", (scene, .06*w, w, np.zeros_like(w), {})
    for name, u in (("crossing", 94), ("disjoint", 128)):
        pair = make([[94, 28], [u, 28]], [2., 2.01], .16)
        jump = np.array([.08, 0.])
        yield name, (pair, jump, np.ones(2), jump.copy(), {})
    high = make([[94, 28], [128, 28]], [2., 2.01], .7)
    yield "disjoint_visible", (high, jump, np.ones(2), jump.copy(), {})
    hidden = make([[90, 28], [90, 28], [120, 28], [144, 16], [-20, 10]],
                  [2., 2.04, 2., 2., 2.], [.99, .6, .65, .65, .65],
                  [5., 1., 2., 2., 2.])
    yield "occlusion", (hidden, np.array([.02, -.08, np.nan, .08, .08]),
                         np.array([1., 1., 1., 0., 1.]), np.array([.02, 0., 0., 0., 0.]), {})
    yield "photos", photo_case(uv)
