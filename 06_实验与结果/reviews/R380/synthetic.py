"""R380 人工场穷举。无需任何真实输入。"""
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"05_算法代码/ellipsoid_gs"))
from field import Rig, validate
from visibility77 import Selector, shares, rc, EPS

RIG = Rig(220, 64, 500., 500., 120., 32., .2)


def make(cases, opacity=.98, joint=None, ids=None, k=RIG):
    """从右眼横坐标、原视差与提议增量反求三维中心和完整三轴。"""
    x, d, delta = np.asarray(cases, float).T
    n = len(d)
    uv = np.column_stack([x+d, np.full(n, k.cy)])
    xyz = k.inverse(uv, d)
    # 用反投影的解析微分，不调用 R370 正投影雅可比。
    inv = np.zeros((n, 3, 3))
    inv[:, 0, 0], inv[:, 1, 1] = xyz[:, 2]/k.fx, xyz[:, 2]/k.fy
    inv[:, :, 2] = -xyz/d[:, None]
    if joint is None:
        joint = np.array([[4., 0., 3.995], [0., 4., 0.], [3.995, 0., 4.]])
    variance, rot = np.linalg.eigh(inv @ joint @ inv.swapaxes(1, 2))
    rot[:, :, 2] *= np.sign(np.linalg.det(rot))[:, None]
    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    src = dict(xyz=xyz, quat=q, scale=np.sqrt(variance), gray=np.linspace(.1, .9, n),
               alpha=np.broadcast_to(np.array(opacity, float), (n,)).copy(),
               id=np.arange(n) if ids is None else np.asarray(ids),
               parent=np.full(n, -1), born=np.zeros(n, int))
    validate(src)
    np.testing.assert_allclose(rc.project(k, src)[1], np.broadcast_to(joint, (n, 3, 3)), atol=1e-10)
    return k, src, delta


def check(scene, temp, serial, record=True):
    k, src, delta = scene
    s = Selector(k, src, delta)
    masks, _, stats = s.solve()
    zero, _, bound = s.solve(0)
    assert np.array_equal(zero["joint"], masks["stable"])
    old = shares(rc.views(k, src))
    old_ok = (old >= .5).all(1)
    err = 0.
    feasible, entries = [], {}
    pool = np.ones(s.size, bool)
    lo, hi = s.values(pool, bound=-1), s.values(pool, bound=1)
    variants = list(itertools.product([False, True], repeat=s.size))
    for bits in variants:
        mask = np.array(bits, bool)
        vis = shares(rc.views(k, rc.transport(k, src, s.delta(mask))))
        test = vis[s.idx[mask]]
        err = max(err, float(np.abs(test-s.values(mask)).max(initial=0.)))
        assert err <= EPS and np.all(test >= lo[mask]-EPS) and np.all(test <= hi[mask]+EPS)
        key = "".join(str(int(t)) for t in bits)
        if (test >= .5).all():
            feasible.append(key)
        if record:
            entries[key or "none"] = test.round(8).tolist()
    optimum = max(v.count("1") for v in feasible)
    counts = {p: int(m.sum()) for p, m in masks.items()}
    assert optimum == stats["upper"] == counts["joint"] and bound["upper"] >= optimum
    for m in masks.values():
        assert "".join(str(int(t)) for t in m) in feasible
    dst, pair, _ = s.export(masks["joint"], Path(temp)/f"{serial}.npz")
    loss = int((old_ok & (shares(pair) < .5).any(1) & (s.delta(masks["joint"]) == 0)).sum())
    return dict(counts=counts, all_old=bool(old_ok.all()), loss=loss, feasible=feasible,
                visibility=entries, max_error=err, variants=len(variants),
                nodes=sum(t[1] for t in stats["search"]), zero_budget_upper=bound["upper"],
                wrong_if_old_true_mm=float(np.linalg.norm(dst["xyz"]-src["xyz"], axis=1).sum()*1000))


def run(tmp):
    tiny = np.array([[.01, 0., .005], [0., .01, 0.], [.005, 0., .01]])
    cases = {
        "mutual": make([(20, 140, 0), (23, 150, 0), (19.75, 103.25, -3.5), (23, 100, 3)], .75),
        "cascade": make([(20, 120, 0), (23, 110, 3), (26, 100, 3), (29, 90, 3), (50, 130, 3)]),
        "withdraw": make([(26, 120, 0), (29, 110, 3), (23, 100, -3.5)]),
        "lost": make([(23, 120, 3), (20, 100, 0)]),
        "wrong": make([(23, 120, 3), (52, 100, -3)]),
        "triple": make([(23, 130, 3), (17, 120, -3), (22, 100, 2)], .72, tiny),
        "replace": make([(23, 130, 3), (17, 120, -3), (22, 100, 2)], [.98, .3, .3], tiny),
        "empty": make([(1, 100, 3), (30, 90, 1)], [.98, 0.], tiny),
        "keep": make([(15, 100, 0)]),
        "tie": make([(17, 103, -3), (23, 97, 3)], .98, tiny, [90, 2]),
        "crossing": make([(20, 100, -3.5), (22, 97, 1.5)], .99, np.diag([.01, .01, 1.69]),
                         k=Rig(180, 1, 500., 500., 120., 0., .2)),
    }
    # 单像素视口，同左心不同中心深度，左眼目标恰好看到 0.5 的前缀。
    unit = Rig(1, 1, 1., 1., 0., 0., .01)
    cases["boundary"] = make([(-.01, .01, 0), (-.005, .005, .001)], [.5, .01], tiny, k=unit)
    a = {name: check(scene, tmp, name) for name, scene in cases.items()}
    for name in ("mutual", "crossing"):
        assert a[name]["feasible"] == ["00", "11"] and a[name]["all_old"], a[name]
    assert list(a["cascade"]["counts"].values()) == [0, 1, 1, 1]
    assert list(a["withdraw"]["counts"].values()) == [0, 0, 0, 1], a["withdraw"]
    assert a["lost"]["loss"] == 1
    assert a["wrong"]["counts"]["joint"] == 2 and a["wrong"]["wrong_if_old_true_mm"] > 0
    assert len(a["triple"]["feasible"]) == 7 and "111" not in a["triple"]["feasible"]
    assert a["replace"]["counts"]["stable"] == 1 and a["replace"]["counts"]["joint"] == 2
    assert a["empty"]["counts"]["joint"] == 0
    assert a["tie"]["visibility"]["11"][0] == [1., 1.]
    assert a["boundary"]["visibility"]["1"][0][0] == .5
    s = Selector(*cases["boundary"])
    assert s.solve()[2]["fallbacks"] > 0
    rng = np.random.default_rng(380)
    total, err = 0, 0.
    for trial in range(24):
        n = 6
        scene = make(np.column_stack([rng.integers(16, 25, n), rng.integers(95, 105, n),
                                      rng.choice([-3., -1., 0., 2., 3.], n)]),
                     rng.uniform(.4, 1., n), tiny if trial % 2 else None, rng.permutation(n))
        if trial % 3 == 0:
            for key in ("alpha", "xyz", "scale", "quat"):
                scene[1][key] = scene[1][key].astype(np.float32)
        row = check(scene, tmp, trial, False)
        total += row["variants"]
        err = max(err, row["max_error"])
    return dict(cases=a, random=dict(scenes=24, variants=total, max_error=err))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    local = ROOT/"local"
    local.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=local) as tmp:
        print(json.dumps(run(tmp), indent=2, allow_nan=False))
