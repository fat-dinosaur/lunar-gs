"""Independent affine image formation for the prespecified alias challenge."""
from dataclasses import dataclass
from itertools import product

import numpy as np


SEED = 2601250917
NOISE = (0.002, 0.015)
SLOPE = (0., 0.045)
DESIGN = (
    [("near", *s) for s in product((24., 40., 60.), (0.03, 0.12, 0.36, 1.),
                                    NOISE, SLOPE, range(3))]
    + [("random", None, None, *s) for s in product(NOISE, SLOPE, range(3))]
    + [("strict", length, 0., sigma, 0., arc)
       for length, sigma, arc in product((40., 64., 88.), NOISE, range(4))]
)


def rng(i, stream):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(SEED, spawn_key=(i, stream))))


def bundles():
    for label in ("near", "random", "strict"):
        ids = [i for i, row in enumerate(DESIGN) if row[0] == label]
        ids = rng(1000, len(ids)).permutation(ids)
        for j, part in enumerate(ids.reshape(-1, 12)):
            yield label, j, part.tolist()


@dataclass(frozen=True)
class Camera:
    matrix: np.ndarray
    alpha: float
    center: np.ndarray
    shape: tuple

    @property
    def grid(self):
        return self

    @staticmethod
    def radial(east, south):
        return east, south

    def project(self, ray, height):
        east, south = ray
        u = east + self.alpha*height
        return tuple(self.center[k]+row[0]*u+row[1]*south
                     for k, row in enumerate(self.matrix))


def cameras(i):
    stream = rng(i, 1)
    alpha = 0.25 if DESIGN[i][0] == "strict" else stream.uniform(0.18, 0.32)
    result = []
    for parallax, shape in ((0., (321, 321)), (alpha, (513, 1025))):
        t = np.deg2rad(stream.uniform(-10., 10.))
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        matrix = np.diag(stream.uniform(0.82, 1.06, 2)) @ rot
        center = (np.asarray(shape[::-1])-1.)/2.
        result.append(Camera(matrix, parallax, center, shape))
    return tuple(result)


def nominal(i):
    return rng(i, 2).uniform(-14., 14.)


def parameters(i):
    kind, period, ratio, noise, slope, arc = DESIGN[i]
    stream = rng(i, 3)
    height = stream.integers(-3200, 3201)/8.
    heading = stream.uniform(-np.pi, np.pi)
    gradient = slope*np.array([np.cos(heading), np.sin(heading)])
    if kind == "strict":
        degrees = -72.+36.*(arc+stream.random())
    else:
        degrees = -90.+60.*(arc+stream.random())
    return dict(height=float(height), bias=nominal(i)+1.37, gradient=gradient,
                degrees=degrees, period=period, noise=noise, ratio=ratio, kind=kind)


def harmonics(i, values):
    """Return cycles/m, signed amplitudes and phases, normalized by nominal RMS."""
    stream = rng(i, 4)
    frequencies, amplitudes = [], []
    kind, ratio = values["kind"], values["ratio"]
    theta = np.deg2rad(values["degrees"])
    if kind != "random":
        unit = (np.array([1., np.tan(theta)]) if kind == "strict" else
                np.array([np.cos(theta), np.sin(theta)]))
        k = unit/values["period"]
        frequencies.extend([k, 2*k, 3*k, k+[0., 1/37.], [0., 1/58.]])
        a = np.array([1., 0.50, 0.24, 0.34, 0.26])
        amplitudes.extend(a*np.sqrt(2./((a@a)*(1.+ratio**2))))
    if kind != "strict":
        angles = theta+stream.uniform(-np.pi, np.pi, 12)
        wavelengths = np.exp(stream.uniform(np.log(7.), np.log(48.), 12))
        frequencies.extend(np.column_stack((np.cos(angles), np.sin(angles)))/wavelengths[:, None])
        fraction = 1. if kind == "random" else ratio/np.sqrt(1.+ratio**2)
        amplitudes.extend([fraction*np.sqrt(2./12.)]*12)
    return (np.array(frequencies), np.array(amplitudes),
            stream.uniform(0., 2*np.pi, len(frequencies)))


def detector(camera, waves, h, gradient, bias, sigma):
    """Exact square-pixel and Gaussian integral of an affine Fourier field."""
    frequency, amplitude, phase = waves
    matrix = camera.matrix
    parallax = matrix[:, 0]*camera.alpha
    true_matrix = matrix + np.outer(parallax, gradient)
    origin = camera.center + parallax*h + [0., bias]
    cycles = frequency @ np.linalg.inv(true_matrix)
    lowpass = np.exp(-2*np.pi**2*sigma**2*(cycles**2).sum(axis=1))
    a = amplitude*lowpass*np.prod(np.sinc(cycles), axis=1)
    y = 2*np.pi*np.outer(np.arange(camera.shape[0])-origin[1], cycles[:, 1])
    x = 2*np.pi*np.outer(cycles[:, 0], np.arange(camera.shape[1])-origin[0]) + phase[:, None]
    return (np.cos(y)*a) @ np.cos(x) - (np.sin(y)*a) @ np.sin(x)


def images(i, *, alias=False):
    """Only camera geometry and observed intensities leave the forward model."""
    params = parameters(i)
    if alias and params["kind"] != "strict":
        raise ValueError("exact alias only exists for the strict controls")
    height = params["height"] + (params["period"]/0.25 if alias else 0.)
    views = cameras(i)
    waves = harmonics(i, params)
    observations = []
    for side, camera in enumerate(views):
        stream = rng(i, 5+side)
        sigma = stream.uniform(0.46, 0.81)
        radiance = detector(camera, waves, height, params["gradient"],
                            params["bias"]*side, sigma)
        gain, offset = stream.uniform(0.9, 1.15), stream.uniform(-0.04, 0.04)
        data = gain*(0.42+0.09*radiance)+offset
        data += stream.normal(0., params["noise"], camera.shape)
        observations.append(data.astype(np.float32))
    return views, observations
