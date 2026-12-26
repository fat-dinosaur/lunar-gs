"""Analytic profiles only. See PROTOCOL.md for the locked parameter grid."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from sensor import edge_coverage, point_weights, weights


ROOT = Path(__file__).resolve().parent
PIXELS = np.arange(-24, 25, dtype=float)
ANGLES = np.deg2rad([-16., 16.])
SIGMA = 0.55
GSD = 0.5
A_TRUE = 0.72
SLOPE = 0.45
FREQ = np.array([0.31, 0.83, 1.57, 2.31])
K = 2*np.pi/11
METHODS = ("unit", "map", "area", "segment", "no_box", "wide")
GRIDS = ("uniform", "irregular", "fine")


def basis(x):
    phase = x[..., None]*FREQ
    return np.concatenate((np.ones_like(phase[..., :1]), np.cos(phase), np.sin(phase)), axis=-1)


def shape(x, mode, phase):
    if mode == "plane":
        return np.ones_like(x)
    return np.cos(K*x+phase)


def texture(x, phase):
    angles = FREQ*x[..., None] + np.array([0.2, 0.6, 0.9, -0.2]) + phase
    return 0.42 + np.cos(angles) @ np.array([0.10, 0.075, 0.055, 0.035])


def observe(mode, phase, nodes=144):
    """Independent continuous ray intersections and Gauss-Legendre quadrature."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    t = 6*t
    w = 6*w*(ndtr((t+0.5)/SIGMA)-ndtr((t-0.5)/SIGMA))
    u = PIXELS[:, None]+t
    stack = []
    for angle in ANGLES:
        s = np.sin(angle)
        j = np.cos(angle)-s*SLOPE
        x = u/j
        for _ in range(9):
            derivative = j if mode == "plane" else j + s*A_TRUE*K*np.sin(K*x+phase)
            x -= (j*x - s*A_TRUE*shape(x, mode, phase) - u)/derivative
        if np.max(np.abs(j*x - s*A_TRUE*shape(x, mode, phase) - u)) > 1.e-10:
            raise ArithmeticError("ray intersection failed")
        stack.append(texture(x, phase) @ w)
    return np.concatenate(stack)


def grid(kind, phase):
    step = 0.25 if kind == "fine" else 1.
    t = np.arange(-48., 48.+0.5*step, step)
    if kind != "uniform":
        t += (0.52/0.60)*np.sin(0.60*t+phase+0.31)
    return t


class Profile:
    """Estimated parameters are scalar height amplitude and shared texture weights."""

    def __init__(self, mode, phase, sampling, method):
        self.x = x = grid(sampling, phase)
        self.base = (np.cos(ANGLES)-SLOPE*np.sin(ANGLES))[:, None]*x
        self.direction = -np.sin(ANGLES)[:, None]*shape(x, mode, phase)
        self.texture_basis = basis(x)
        self.method = method

    def matrix(self, a):
        projected = self.base + self.direction*a
        design = []
        for u in projected:
            if self.method in ("unit", "map", "area"):
                w = point_weights(self.x, u, PIXELS, SIGMA, self.method)
            else:
                sigma = 0.85 if self.method == "wide" else SIGMA
                w = weights(u, PIXELS, sigma, box=self.method != "no_box")
            design.append(w @ self.texture_basis)
        return np.vstack(design)


def project(design, observations):
    beta, _, rank, _ = np.linalg.lstsq(design, observations, rcond=None)
    if rank != design.shape[1]:
        raise ArithmeticError("texture design rank loss")
    return design @ beta - observations, beta


def estimate(model, observations):
    """The fitter receives neither the true amplitude nor the radiance coefficients."""
    def loss(a):
        residual, _ = project(model.matrix(a), observations)
        return residual @ residual

    coarse = np.linspace(-0.5, 1.5, 9)
    scores = np.array([loss(a) for a in coarse])
    i = scores.argmin()
    lo, hi = coarse[max(i-1, 0)], coarse[min(i+1, len(coarse)-1)]
    result = minimize_scalar(loss, method="bounded", bounds=(lo, hi),
                             options={"xatol": 1.e-9})
    if not result.success:
        raise RuntimeError("bounded minimization failed")
    if scores[i] <= result.fun:
        return float(coarse[i]), np.sqrt(scores[i]/len(observations))
    return float(result.x), np.sqrt(result.fun/len(observations))


def diagnostic(model, observations, truth):
    """First-order displacement of the profiled objective around truth."""
    design = model.matrix(truth)
    step = 2.e-5
    change = (model.matrix(truth+step)-model.matrix(truth-step))/(2*step)
    residual, beta = project(design, observations)
    derivative = -project(design, change @ beta)[0]
    h2 = derivative @ derivative
    if h2 <= 1.e-18:
        raise ArithmeticError("no local geometric information")
    return -residual @ derivative/h2, np.sqrt(h2)


def surface_rows():
    noise_gen = np.random.Generator(np.random.PCG64(3))
    for mode in ("plane", "wave"):
        for i in range(4):
            phase = i*np.pi/2
            clean = observe(mode, phase)
            noise = noise_gen.normal(0., 0.008, size=clean.shape)
            for sd, observed in ((0., clean), (0.008, clean+noise)):
                for sampling in GRIDS:
                    for name in METHODS:
                        model = Profile(mode, phase, sampling, name)
                        fit, rmse = estimate(model, observed)
                        shift, info = diagnostic(model, observed, A_TRUE)
                        yield dict(mode=mode, phase=i, noise_sd=sd, grid=sampling, method=name,
                                   estimate_m=fit*GSD, bias_m=(fit-A_TRUE)*GSD,
                                   rmse=rmse, first_order_m=shift*GSD, derivative_norm=info)


def edge_rows():
    # Equal subpixel phase in the symmetric pair isolates a common image shift.
    edge_x, edge_z = 0.17, 0.
    t, w = np.polynomial.legendre.leggauss(32)
    pixels = np.arange(-8., 9.)
    foreground, background = 0.72, 0.16
    for tau in (1., 4., 10.):
        for name in ("ray", "post", "density"):
            shifts, residuals = [], []
            for angle in ANGLES:
                c, s = np.cos(angle), np.sin(angle)
                center = c*edge_x - s*edge_z
                # Integrate a Gaussian-blurred half plane over each unit pixel.
                front = ndtr((center-pixels[:, None]-t/2)/SIGMA) @ (w/2)
                target = background + (foreground-background)*(1-np.exp(-tau))*front

                def loss(position):
                    weight = edge_coverage(position, pixels, SIGMA, tau, name, c-s*SLOPE)
                    diff = background + (foreground-background)*weight - target
                    return np.mean(diff*diff)

                fit = minimize_scalar(loss, bounds=(-3, 3), method="bounded",
                                      options={"xatol": 1.e-10})
                if not fit.success:
                    raise RuntimeError("edge fit failed")
                shifts.append(float(fit.x-center))
                residuals.append(fit.fun)
            x, z = np.linalg.solve(np.column_stack((np.cos(ANGLES), -np.sin(ANGLES))), shifts)
            yield dict(thickness=tau, method=name, left_shift_px=shifts[0],
                       right_shift_px=shifts[1], x_bias_m=x*GSD, z_bias_m=z*GSD,
                       rmse=np.sqrt(np.mean(residuals)))


def write_or_compare(rows, name, verify):
    path = ROOT / name
    if not verify:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return
    with path.open(encoding="utf-8", newline="") as f:
        for fresh, saved in zip(rows, csv.DictReader(f), strict=True):
            if fresh.keys() != saved.keys():
                raise ValueError("wrong columns")
            for key, value in fresh.items():
                if isinstance(value, str):
                    if value != saved[key]:
                        raise ValueError("method or case mismatch")
                else:
                    np.testing.assert_allclose(value, float(saved[key]), rtol=0., atol=1.e-7)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    if not opts.verify and any((ROOT / n).exists() for n in ("profiles.csv", "edges.csv")):
        parser.error("records already exist, use --verify")
    start = time.perf_counter()
    profiles, edges = list(surface_rows()), list(edge_rows())
    write_or_compare(profiles, "profiles.csv", opts.verify)
    write_or_compare(edges, "edges.csv", opts.verify)
    print(len(profiles), "profiles", len(edges), "edges", time.perf_counter()-start, "s")


if __name__ == "__main__":
    main()
