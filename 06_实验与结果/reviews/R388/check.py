"""Deterministic preflight. No file reads beyond the committed program."""
from pathlib import Path
import runpy
import numpy as np

lab = runpy.run_path(str(Path(__file__).with_name("inputs.py")))
first, ray = lab["first"], lab["ray"]


def stencil():
    lookup = [0, 1, 2, 4, 5, 8]
    coords = ray.PROBES.reshape(-1, 2)[lookup]
    rng = np.random.default_rng(388)
    for rho in first["RHO"]:
        data = first["probes"](*first["xyz_cov"](rho))
        target = 2*np.sqrt(1-rho*rho)/40

        def test(sample):
            y = sample[0].ravel()[lookup]
            w = ray.ae6(coords, y)[-1]
            return abs(np.sqrt(w)/target-1)

        ok = bad = 0
        for _ in range(100):
            try:
                ok += test(data+rng.normal(0., .001, data.shape)) < .20
            except (ValueError, np.linalg.LinAlgError):
                bad += 1
        print("AE6 rho / noiseless rel / success / rejected", rho, test(data), ok, bad)


def finite():
    for name in ("W1", "off"):
        cam, xyz, c = lab["fixture"](name)
        pixels, eye = lab["grid"](cam, xyz)
        p = cam.matrix(xyz)
        a = ray.project(p @ c @ p.T)
        par = np.r_[cam.f/xyz[2]*np.r_[xyz[:2], cam.baseline], np.log(a[:3]), a[3:]]
        exact = ray.ray_value(cam, xyz, c, pixels, eye)
        predicted, grad = ray.rays3(par, pixels, eye, diff=True)
        rival = ray.screen(par, pixels, eye)
        eps = np.eye(9)*1e-6
        def check(fn, j):
            jac = np.stack([(fn(par+e)-fn(par-e))*5e5 for e in eps], axis=1)
            return np.max(abs(j-jac))
        err = check(lambda x: ray.rays3(x, pixels, eye), grad)
        _, clean = lab["images"](name)
        model = ray.Profile(lab["noisy"](clean, 3880), "ray", 2)
        profiled = check(model.loss, model.derivative(par))
        print(name, "physical screen derivative profiled", abs(exact-predicted).max(),
              abs(exact-rival).max(), err, profiled)
        assert max(abs(exact-predicted).max(), abs(exact-rival).max()) < 1e-9
        assert max(err, profiled) < 1e-5


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    stencil()
    finite()
