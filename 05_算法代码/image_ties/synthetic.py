"""Synthetic observations, independent of the estimator and all terrain datasets."""
import numpy as np
from scipy.ndimage import gaussian_filter


POSITIVE = ("shift", "relief", "drift", "shadow")
NEGATIVE = ("flat", "stripe", "repeated", "unrelated")
MODES = POSITIVE+NEGATIVE+("alias",)
MIDDLE = 72.
Y, X = np.mgrid[32:113:16, 32:113:16]
CENTERS = np.column_stack((X.ravel(), Y.ravel())).astype(float)


def _texture(x, y, mode, seed, stream):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(stream,))))
    if mode == "flat":
        return np.full_like(x, 0.4)
    if mode == "stripe":
        return 0.4 + 0.15*np.sin(1.15*x)+0.05*np.cos(0.72*x)
    if mode == "repeated":
        return 0.4 + 0.10*np.cos(np.pi*x/2)+0.10*np.sin(np.pi*y/2)
    value = np.zeros_like(x)
    for k in np.linspace(0.48, 2.02, 24):
        heading = rng.uniform(-np.pi, np.pi)
        kx, ky = k*np.cos(heading), k*np.sin(heading)
        if mode == "alias":
            ky = round(ky*13/(2*np.pi))*(2*np.pi/13)
        value += np.sin(x*kx + y*ky + rng.uniform(-np.pi, np.pi))
    return 0.4 + 0.28*np.tanh(0.31*value)


def _shadow(x, y):
    return ((x-63.-0.1*y)**2+(y-62.)**2 < 19.**2) | (x+0.35*y > 136.)


def _offset(x, y, e, line, mode):
    terrain = 1.65
    if mode in ("relief", "drift", "shadow"):
        terrain += 1.3*np.sin(0.096*x+0.045*y) + 0.43*np.cos(0.05*x-0.13*y)
    offset = 13.42 if mode == "alias" else 0.42
    if mode == "drift":
        offset += 0.0065*(y-MIDDLE)
    return terrain*e[0]+offset*line[0], terrain*e[1]+offset*line[1]


def images(seed, mode, degrees):
    angle = np.deg2rad(degrees)
    e = np.array([np.cos(angle), np.sin(angle)])
    line = np.array([0., 1.]) if mode == "alias" else np.array([0.15, 1.])
    y, x = np.mgrid[:288, :288].astype(float)*0.5-0.25
    left = _texture(x, y, mode, seed, 0)
    xx, yy = x.copy(), y.copy()
    for _ in range(16):
        dx, dy = _offset(xx, yy, e, line, mode)
        xx, yy = x-dx, y-dy
    dx, dy = _offset(xx, yy, e, line, mode)
    if np.max(np.hypot(xx+dx-x, yy+dy-y)) > 1.e-8:
        raise ArithmeticError("inverse warp residual")
    right = _texture(xx, yy, mode, seed, 1 if mode == "unrelated" else 0)
    right = 1.12*right+0.024
    if mode == "shadow":
        right = np.where(_shadow(x, y), 0.035*right, right)

    def detector(data, index):
        image = gaussian_filter(data.reshape(144, 2, 144, 2).mean(axis=(1, 3)), 0.65)
        if mode != "flat":
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                seed, spawn_key=(2, index))))
            image = image + rng.normal(0., 0.0075, image.shape)
        return image

    return detector(left, 0), detector(right, 1), e, line


def truth(mode, e, line):
    x, y = CENTERS.T
    dx, dy = _offset(x, y, e, line, mode)
    vector = np.broadcast_to(np.array([dx, dy]).T, CENTERS.shape).copy()
    obscured = _shadow(x+vector[:, 0], y+vector[:, 1]) if mode == "shadow" else np.zeros_like(x, bool)
    line_error = np.full_like(x, 13.42 if mode == "alias" else 0.42)
    if mode == "drift":
        line_error += 0.0065*(y-MIDDLE)
    return vector, obscured, line_error
