"""Independent radial inversion, ambiguity witness and two-point limit."""
from pathlib import Path
import runpy
import numpy as np
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

first = runpy.run_path(str(Path(__file__).with_name("first.py")))
ray = first["ray"]


def w0():
    cam = ray.Camera(300., .3)
    xyz = np.array([0., 0., 2.])
    r = Rotation.from_euler("ZYX", [25., 35., -15.], degrees=True).as_matrix()
    c = r @ np.diag(np.array([.06, .035, .09])**2) @ r.T
    axis = np.arange(3)*np.pi/3
    e = np.array([np.sin(axis), -np.cos(axis)]).T
    x = .04*np.array([-2., -1., 1., 2.])
    grid = cam.f*(e[:, None, :]*x[None, :, None])
    image = .15+.7*ray.ray_value(cam, xyz, c, grid, 0)

    # Solve along straight radial lines by matching 1, r, r^2 coefficients.
    phi = -2*np.log((image-.15)/.7)
    coeff = np.linalg.lstsq(np.vander(x, 3, increasing=True),
                            ((xyz[2]*x)**2/phi).T, rcond=None)[0]
    intercept, linear, square = coeff
    d1, d2 = e.T
    mat = np.stack([d1*d1, 2*d1*d2, d2*d2], axis=1)
    a, b, f = np.linalg.solve(mat, 1/intercept)
    cov = np.linalg.inv([[a, b], [b, f]])
    slope = np.linalg.solve(e.T @ e, e.T @ (-.5*linear/intercept))
    v = square-linear**2/(4*intercept)
    transform = np.eye(3)
    transform[2, :2] = slope
    joint = np.zeros((3, 3))
    joint[:2, :2], joint[2, 2] = cov, v.mean()
    fit = transform @ joint @ transform.T
    print("W0 relative Frobenius / spread / variance", np.linalg.norm(c-fit)/np.linalg.norm(c),
          v.std(), v.mean())


def check():
    samples = []
    for rho in (.995, .987):
        obs = first["probes"](*first["xyz_cov"](rho))
        samples.append(obs)
        x, y = ray.PROBES.reshape(-1, 2).T
        d, a, b, g = 40., 6.25, 4., 5*rho
        l, r = x-.15*y, x+.10*y
        for k, (u, size, alt, odd) in enumerate([
                (l, a, b, r-g*l/a), (r, b, a, g*r/b-l)]):
            p = u*u/size + (y/1.75)**2
            den = (1+odd/d)**2+(alt-g*g/size)*p/d**2
            assert np.max(abs(obs[k].ravel()-np.exp(-.5*p/den))) < 1e-12
    delta = np.linalg.norm(samples[0]-samples[1])
    print("24 rays, distance / error floor", delta, ndtr(-delta/.002))
    for g1, g2, b, amp in [(.8, .64, .6, .4), (.9, .82, .2, .8)]:
        k = np.log(g2)/np.log(g1)
        t = (4-k)/(4*(k-1))
        p = -2*(1+t)*np.log(g1)
        e = t/p
        q = p*np.array([0., 1., 4.])
        out = b+amp*np.exp(-.5*q/(1+e*q))
        assert np.max(abs(out-[1., .92, .856])) < 1e-13
        print("13 rays, p / eta / levels", p, e, out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests require assertions")
    w0()
    check()
