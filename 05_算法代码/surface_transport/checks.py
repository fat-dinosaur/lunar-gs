"""Unit checks, including rejected geometries, not an estimator benchmark."""
import numpy as np

from . import Camera, Surface, push, ray
from .fixtures import build, perturb, strip, views, grid


def maxabs(a):
    return float(np.max(np.abs(a)))


def plane():
    field = Surface([[0., 0.]], [[[1., .5, 0.], [.6, .1, 0.]]])
    cam = Camera(.5, 1, 1, 1., (-2., 2.), (0., 0., 1.))
    delta = np.zeros_like(field.coeff)
    delta[0, 0, 0] = 1.
    lam = 2/np.sqrt(5)
    errors = {}
    for f in (push, ray):
        out = f(field, cam, 5, direction=delta)
        errors[f.__name__] = [maxabs(out["image"] - .56*lam), maxabs(out["jvp"] + .04*lam)]
    field = strip(1.)
    split = Surface(field.centers[[0, 0, 1]], field.coeff[[0, 0, 1]],
                    scale=1., mass=[.37, .63, 1.])
    a, b = push(field, cam, 9), push(split, cam, 9, parts=True)
    errors["split_and_sum"] = [maxabs(a["image"] - b["image"]),
                               maxabs(b["image"] - b["parts"].sum(axis=-1))]
    if max(max(v) for v in errors.values()) > 1e-10:
        raise ArithmeticError(errors)
    return errors


def gradient():
    table = {}
    delta = perturb()
    pixel_bar = np.cos(np.arange(12)).reshape(3, 4)
    for k in ("gaussian", "cubic"):
        for order in (1, 2):
            field = build("smooth", k, order)
            cam = views[1]
            eps = 1e-5
            a, b = (field.replace(field.coeff + sign*eps*delta) for sign in (1, -1))
            fd = {}
            for f in (push, ray):
                g = f(field, cam, 5, direction=delta)["jvp"]
                dg = (f(a, cam, 5)["image"] - f(b, cam, 5)["image"])/(2*eps)
                fd[f.__name__] = maxabs(dg - g)
            data = push(field, cam, 5, direction=delta, residual=pixel_bar, parts=True)
            gap = abs(float(np.vdot(data["jvp"], pixel_bar) - np.vdot(data["vjp"], delta)))
            add = maxabs(data["image"] - data["parts"].sum(axis=-1))
            if gap > 1e-9 or max(fd.values()) > 1e-6 or add > 1e-10:
                raise ArithmeticError((gap, fd, add))
            table[k + str(order)] = dict(fd=fd, adjoint=gap, additivity=add)
    return table


def rejected():
    def one(z=0., dx=0., rho=.5):
        return Surface([[0., 0.]], [[[z, dx, 0.], [rho, 0., 0.]]])
    cam = Camera(.5, 1, 1, 1., (-2., 2.), (0., 0., 1.))
    fails = {}
    for case, field in (("fold", one(dx=-2.5)), ("gap", one(5.)), ("albedo", one(rho=-.1))):
        for f in (push, ray):
            try:
                f(field, cam, 4)
            except ValueError as err:
                fails[case + "_" + f.__name__] = str(err)
            else:
                raise ArithmeticError(case)
    try:
        Surface(grid[:3], np.zeros((3, 2, 3)), radius=2.)
    except ValueError as err:
        fails["collinear"] = str(err)
    else:
        raise ArithmeticError("rank")
    return fails


def strips():
    # Half of the signed difference between the two views. The integral in u is exact.
    g, w = np.polynomial.legendre.leggauss(48)
    table = []
    for c, common in ((0., False), (1., False), (1., True)):
        for size in (1., .5, .25, .125):
            t = np.tanh(c*size*g/2)
            light = 1/np.sqrt(1 + (.3*c*(1 - t*t))**2)
            k = -.5*.3*.1
            beta = np.ones_like(t) if common else t

            def avg(v):
                return float(np.dot(v*light, w)/2)

            true = k*avg(t*beta)
            tangent = k*avg(c*size*g/2*beta)
            separate = k*avg(t if common else np.ones_like(t))
            field = strip(c, common)
            cams = [Camera(s, 1, 1, size, (-1., 1.), (0., 0., 1.)) for s in (.5, -.5)]

            def contrast(f, n, **kwargs):
                a, b = (f(field, cam, n, **kwargs)["image"].item() for cam in cams)
                return (a - b)/2

            p = contrast(push, 2, ny=128)
            r = contrast(ray, 10)
            if abs(r - true) > 1e-10 or ((not c or common) and abs(p) > 1e-10):
                raise ArithmeticError((r, p, true))
            if abs(p - true) > 1e-6:
                raise ArithmeticError("strip integral")
            table.append(dict(c_m=c, common=common, width_m=size, true=true, forward=p,
                              inverse=r, center=0., center_material=0., tangent=tangent,
                              shifted=separate, center_error=-true, tangent_error=tangent - true,
                              shift_error=separate - true))
    return table


def split_stencil():
    """Post-run regression: nonuniform masses in the second-order neighbour fit."""
    f = build("smooth", "gaussian", 2)
    w = np.ones(len(grid) + 1)
    w[40], w[-1] = .37, .63
    g = Surface(np.vstack((grid, grid[40])), np.concatenate((f.coeff, f.coeff[40:41])),
                mass=w, radius=1.01)
    error = max(maxabs(push(f, cam, 8)["image"] - push(g, cam, 8)["image"]) for cam in views)
    if error > 1e-10:
        raise ArithmeticError(error)
    return error


def check():
    return dict(affine=plane(), derivatives=gradient(), rejected=rejected(), counterexample=strips())
