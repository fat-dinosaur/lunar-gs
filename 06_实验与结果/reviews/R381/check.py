"""R381 first-order, opacity, identity and budget invariants."""

import runpy
from pathlib import Path
import numpy as np

case = runpy.run_path(str(Path(__file__).with_name("trial.py")))
ac = case["ac"]
rig = case["RIG"]


def check():
    if not __debug__:
        raise RuntimeError("请启用断言")
    rng = np.random.default_rng(417)
    n = 4
    x = np.c_[[10., 12., 13., 14.], [1.43, 1.71, 2.19, 4.3], rng.uniform(0, 0.8, (n, 2))]
    model = ac.Screen(x, np.array([4., 3.7, 4.4, 4.1]), np.array([0.8, 1., 0.9, 1.4]),
                      rng.uniform(-0.2, 0.2, (n, 2)), np.array([0.7, 0.91, 0.6, 0.4]),
                      np.array([0.82, 0.2, 0.5, 0.65]))
    rays = ac.Rays.from_images([np.zeros((9, 22))]*2, [np.ones((9, 22), bool)]*2)
    frame = ac.render(model, x, rays, list(range(n)))
    assert np.max(abs(frame.weights.sum(axis=0)+np.expm1(-frame.rates.sum(axis=0)))) < 1e-12
    assert np.min(frame.visibility) >= 0 and np.max(frame.visibility) <= 1+1e-12
    eps = 1e-6
    fd = [(ac.render(model, x+e, rays).image - ac.render(model, x-e, rays).image)/(2*eps)
          for e in (eps*np.eye(n*4)).reshape(-1, n, 4)]
    diff = np.max(abs(frame.jac-np.array(fd).T))
    print("analytic error", diff)
    assert diff < 1e-7
    data = ac.Rays(rays.xy, rays.eye, frame.image)
    for i in range(n):
        assert ac.exclusion(model, data, frame, i) < 1e-18
    for rho in (0.25, 0.75, 0.995):
        state = ac.lift(rig, model, rho, case["lineage"](n))
        scr, check_rho = ac.from_field(rig, state)
        assert np.max(abs(check_rho-rho)) < 1e-10
        assert np.max(abs(ac.render(scr, scr.x, rays).image-frame.image)) < 1e-10
        out, result = ac.update(rig, state, data)
        assert result.tag == "ALREADY_FIT"
        assert all(np.array_equal(state[k], out[k]) for k in state)
    try:
        ac.lift(rig, model, 1., case["lineage"](n))
    except ValueError:
        pass
    else:
        raise AssertionError("rank-two limit not a valid SPD input")
    reject = ac.solve(model, rays, budget=2)
    assert reject.audit["eval"] == 2 and np.array_equal(reject.proposal, x)
    print("invariants OK")


if __name__ == "__main__":
    check()
