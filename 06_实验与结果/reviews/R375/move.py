"""R370 CPU renderer on newly constructed positive definite fields, no file inputs."""
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from field import Rig
from recenter76 import project, transport, views
from raybox77 import action_edge, edge_change, footprint, raybox


K = Rig(160, 48, 600., 600., 80., 24., 1.)
TAU = 1.e-9


def create(right_columns, disparities, peaks, axes):
    d = np.asarray(disparities, float)
    n = len(d)
    uv = np.stack((np.asarray(right_columns)+d, np.full(n, 24.)), axis=1)
    return dict(xyz=K.inverse(uv, d), quat=np.tile([1., 0., 0., 0.], (n, 1)),
                scale=np.asarray(axes, float), gray=np.full(n, .4), alpha=np.array(peaks),
                id=np.arange(n), parent=np.full(n, -1), born=np.zeros(n, int))


def sample(state, eye, pixel, lower, upper):
    # Enclose the ideal renderer defined by the original projected doubles.
    q, C = project(K, state)
    H = np.array([[1., 0., -float(eye)], [0., 1., 0.]])
    uv, screen = q@H.T, H@C@H.T + .3*np.eye(2)
    z = list(map(F, state['xyz'][:, 2]))
    near, far, al, ah, old = [], [], [], [], []
    for i, (l, h) in enumerate(zip(lower, upper, strict=True)):
        d = F(600)/z[i]
        near.append(F(600)/(d+F(h)))
        far.append(F(600)/(d+F(l)))
        X = F(pixel[0])-F(uv[i, 0])
        Y = F(pixel[1])-F(uv[i, 1])
        s = screen[i]
        p = state["alpha"][i]
        xx, xy, yy = s[0, 0], s[0, 1], s[1, 1]
        args = X, Y, (xx, xy, yy), p
        box = footprint(*args, (l, h) if eye else (0, 0))
        center = footprint(*args)
        old.append(sum(center)/2)
        al.append(box[0])
        ah.append(box[1])
    result = raybox(near, far, al, ah)
    return result, (z, near, far), (old, al, ah)


def render(state, step, eye):
    view = views(K, transport(K, state, np.array(step, dtype=float)))[eye]
    assert np.isfinite(view['image']).all()
    return view


def read(view, point):
    x, y = point
    if view['alpha'][y, x] <= 1.e-6:
        return None
    return float(view['z'][y, x])


def pair(state, eye, first, span):
    near = (first, 24)
    far = (first+1, 24)
    low = [min(x, 0) for x in span]
    high = [max(x, 0) for x in span]
    a, geometry, p = sample(state, eye, near, low, high)
    b, _, q = sample(state, eye, far, low, high)
    edge = edge_change(*geometry, p, q, coverage_floor=F(1, 10**6))
    assert edge is not None
    old = render(state, [0]*3, eye)
    v0 = read(old, far)-read(old, near)
    assert abs(v0-float(edge.before)) < TAU
    actual, err = [], 0.
    for step in product(*[(0, x) for x in span]):
        out = render(state, step, eye)
        D = [read(out, at) for at in (near, far)]
        for box, d in zip((a, b), D):
            assert d is not None and not box.unanswered
            err = max(err, float(box.outer[0])-d, d-float(box.outer[1]))
        drift = D[1]-D[0]-v0
        err = max(err, float(edge.outer[0])-drift, drift-float(edge.outer[1]))
        actual.append(drift)
    assert err <= TAU
    ends = [sample(state, eye, point, span, span) for point in (near, far)]
    def midpoint(hit, i):
        return (hit[2][1][i]+hit[2][2][i])/2
    opts = [[(geometry[0][i], p[0][i], q[0][i]),
             (ends[0][1][1][i], midpoint(ends[0], i), midpoint(ends[1], i))]
            for i in range(3)]
    result = action_edge(opts)
    assert result.status == "ok"
    assert float(result.outer[0])-TAU <= min(actual) <= max(actual) <= float(result.outer[1])+TAU
    print("eye", eye, "span", span, "fixed", edge.fixed_order, "n", len(actual),
          "excess_m %.4g" % err)
    for tag, box in (("separate", edge.separate), ("shared_intersection", edge.outer),
                     ("blocks "+str(result.counts), result.outer),
                     ("actual", (min(actual), max(actual)))):
        print(tag, "[%.6f, %.6f] mm" % tuple(float(x)*1000 for x in box))


def moving():
    state = create([50., 51., 50.5], [60., 60.5, 58.], [.62, .64, .6],
                   [[.022, .016, .004], [.021, .017, .005], [.018, .015, .004]])
    for span in ((.01, -.01, .02), (2., -1., 1.5)):
        pair(state, 0, 110, span)
        pair(state, 1, 50, span)


def enter():
    state = create([50., 48.], [60., 50.], [.8, .6],
                   [[.001, .0012, .0008], [.012, .01, .003]])
    p = (48, 24)
    samples = [read(render(state, [k/16, 0], 1), p) for k in range(65)]
    assert all(x is not None for x in samples)
    assert samples[0] == samples[-1] == 12. and samples[32] < 11
    print("enter: endpoints, middle, sampled-min", samples[0], samples[-1], samples[32],
          min(samples))
    enclosures = []
    for n in [1, 4, 16, 64]:
        segs = [sample(state, 1, p, [F(4*j, n), 0], [F(4*j+4, n), 0])[0]
                for j in range(n)]
        assert not any(x.unanswered for x in segs)
        lo = min(r.outer[0] for r in segs)
        hi = max(r.outer[1] for r in segs)
        for j, val in enumerate(samples):
            part = segs[min(j*n//64, n-1)].outer
            assert float(part[0])-TAU <= val <= float(part[1])+TAU
        enclosures.append((lo, hi))
        print("pieces", n, "hull_m", float(lo), float(hi), "lower slack to grid_mm",
              1000*(min(samples)-float(lo)))
    assert enclosures[0][0] < enclosures[-1][0]
    # If the back layer disappears, the moving foreground can be the only answer.
    single = create([50.], [60.], [.8], [[.001, .0012, .0008]])
    result = sample(single, 1, p, [0], [4])[0]
    assert result.unanswered and result.outer is not None
    assert read(render(single, [0], 1), p) is None
    assert read(render(single, [2], 1), p) is not None
    print("single possibly missing", result.unanswered, tuple(map(float, result.outer)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    moving()
    enter()
    print("OK")
