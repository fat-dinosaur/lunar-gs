"""Independent confirmation generator. No images or peaks read from disk."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter

from archive import Camera, detector


SEED = 872409317
NOISE = ("white", "colored", "scene")
CAMERAS = ("aligned", "oblique", "perturbed")
DESIGN = (
    [("near", *row) for row in product((24., 40., 60.), (0.03, 0.12, 0.36, 1.), NOISE, CAMERAS)]
    + [("random", None, None, NOISE[j % 3], CAMERAS[(j//3+j) % 3]) for j in range(12)]
    + [("strict", length, 0., NOISE[(j+index) % 3], camera)
       for index, length in enumerate((40., 64., 88.))
       for camera in CAMERAS[:2] for j in range(4)]
    + [("unrelated", None, None, NOISE[j % 3], CAMERAS[(j//3+j) % 3]) for j in range(12)]
)


def rng(i, stream):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(SEED, spawn_key=(i, stream))))


def bundles():
    for key, label in enumerate(("near", "random", "strict", "unrelated")):
        indices = [i for i, row in enumerate(DESIGN) if row[0] == label]
        order = rng(200, key).permutation(indices)
        yield from order.reshape(-1, 12).tolist()


def nominal(i):
    return rng(i, 1).uniform(-14., 14.)


def common(group):
    s = rng(300, group)
    return float(s.choice([-1., 1.])*s.uniform(0.6, 2.5))


def rotation(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Oblique(Camera):
    direction: np.ndarray

    def project(self, ray, height):
        east, south = ray
        x = east + self.direction[0]*height*self.alpha
        y = south + self.direction[1]*height*self.alpha
        return tuple(self.center[k]+row[0]*x+row[1]*y for k, row in enumerate(self.matrix))


def parameters(i):
    label, length, ratio, noise, geometry = DESIGN[i]
    stream = rng(i, 2)
    group = next(n for n, ids in enumerate(bundles()) if i in ids)
    height = float(stream.integers(-3200, 3201)/8)
    bias = common(group)+nominal(i)+stream.uniform(-0.08, 0.08)
    pitch = 0. if label == "strict" else 0.045*(i % 2)
    slope = rotation(stream.uniform(-180., 180.))[:, 0]*pitch
    nominal_axis = (0. if geometry == "aligned" else
                    stream.choice([-1., 1.])*stream.uniform(10., 25.))
    error = stream.choice([-0.45, 0.45]) if geometry == "perturbed" else 0.
    return dict(height=height, bias=bias, slope=slope, alpha=0.25 if label == "strict"
                else stream.uniform(0.18, 0.32), nominal_axis=nominal_axis,
                actual_axis=nominal_axis+error, noise=noise, label=label,
                period=length, ratio=ratio, group=group)


def spectrum(i, p, other=False):
    s = rng(i, 4 if other else 3)
    # Coordinates in the actual baseline basis, shared by both detectors.
    strict = p["label"] == "strict"
    theta = s.uniform(-65., 65.) if strict else s.uniform(-90., 90.)
    frequencies, amplitudes = [], []
    if p["period"] is not None:
        unit = (np.array([1., np.tan(np.deg2rad(theta))]) if strict
                else rotation(theta)[:, 0])
        k = unit/p["period"]
        frequencies.extend([k, 2*k, 3*k, k+[0., 1./41.], [0., 1./61.]])
        weights = np.array([1., 0.48, 0.26, 0.30, 0.24])
        amplitudes.extend(weights*np.sqrt(2./((weights@weights)*(1.+p["ratio"]**2))))
    if not strict:
        a = s.uniform(-np.pi, np.pi, 14)
        wavelengths = np.exp(s.uniform(np.log(7.), np.log(48.), 14))
        frequencies.extend(np.column_stack((np.cos(a), np.sin(a)))/wavelengths[:, None])
        ratio = p["ratio"]
        factor = 1. if ratio is None else ratio/np.sqrt(1.+ratio**2)
        amplitudes.extend([factor*np.sqrt(2./14.)]*14)
    return (np.asarray(frequencies), np.asarray(amplitudes),
            s.uniform(0., 2*np.pi, len(frequencies)), s.uniform(0., 2*np.pi, len(frequencies)))


def images(i, *, alias=False):
    p = parameters(i)
    if alias and p["label"] != "strict":
        raise ValueError("not periodic")
    h = p["height"] + (p["period"]/0.25 if alias else 0.)
    true_basis = rotation(p["actual_axis"])
    public_direction = rotation(p["nominal_axis"])[:, 0]
    slope = true_basis.T @ p["slope"]
    cameras, observations = [], []
    for side, shape in enumerate(((321, 321), (769, 1025))):
        s = rng(i, 5+side)
        mat = np.diag(s.uniform(0.82, 1.06, 2)) @ rotation(s.uniform(-10., 10.))
        center = (np.asarray(shape[::-1])-1.)/2.
        alpha = p["alpha"]*side
        cameras.append(Oblique(mat, alpha, center, shape, public_direction))
        actual = Camera(mat @ true_basis, alpha, center, shape)
        wave = spectrum(i, p, bool(side) and p["label"] == "unrelated")
        sigma = s.uniform(0.46, 0.81)
        extra = p["bias"]*side
        contrast = detector(actual, wave[:3], h, slope, extra, sigma)
        plane = s.uniform(0.9, 1.15)*(0.42+0.09*contrast)+s.uniform(-0.04, 0.04)
        noise = s.standard_normal(shape)
        if p["noise"] == "white":
            plane += 0.005*noise
        elif p["noise"] == "colored":
            # Conditional detector noise: short-range correlation and signal dependence.
            colored = gaussian_filter(noise, 1.1, mode="reflect")
            gain = 0.6+0.4*np.clip(np.abs(contrast), 0., 2.)
            plane += 0.015*gain*colored/colored.std()
        else:
            # Same surface-fixed phase field with view-dependent contrast.
            field = detector(actual, (wave[0], wave[1], wave[3]), h, slope, extra, sigma)
            plane += (0.012 if not side else 0.006)*field+0.008*noise
        observations.append(plane.astype(np.float32))
    return tuple(cameras), observations
