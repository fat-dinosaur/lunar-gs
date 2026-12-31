"""Generate the fixed R386 stereo set, with observations separate from truth."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "05_算法代码" / "ellipsoid_gs"))
import field  # noqa: E402


K = field.Rig(160, 64, 180.0, 175.0, 79.5, 31.5, 0.36)
SEEDS = (76471, 35117, 99643, 13249, 81937, 62347,
         50221, 28817, 95773, 55933, 10651, 47591)

# Each row gives u, v, disparity, local axis scales in pixel units,
# angle around the viewing frame's z axis (degrees), peak alpha and gray.
CASES = (
    ("isolated_a", (
        (102, 12, 66,   1.6, 1.7, .7,   0, .90, .93),
        (139, 13, 64.5, 2.3, 2.0, .8,  28, .86, .88),
        (110, 45, 75,   1.9, 2.1, .9, -23, .85, .94),
        (146, 47, 69,   2.6, 2.5, .6,  15, .93, .96),
    )),
    ("isolated_b", (
        (112, 10, 80,   2.1, 2.0, .8,  15, .86, .92),
        (145, 19, 68,   1.6, 2.4, .6, -40, .91, .87),
        (98,  45, 74.5, 2.6, 1.8, .9,  35, .83, .98),
        (137, 49, 61,   2.2, 1.7, .6,  60, .96, .94),
    )),
    ("isolated_c", (
        (101, 16, 69.5, 2.4, 2.6, .8, -20, .85, .96),
        (132, 11, 71,   1.8, 2.1, .9,  55, .92, .91),
        (117, 53, 77,   1.6, 1.6, .7,   0, .90, .95),
        (149, 40, 65,   2.5, 1.9, .8,  34, .87, .89),
    )),
    ("isolated_d", (
        (108, 12, 73.5, 1.9, 1.6, .5, -32, .88, .92),
        (145, 16, 83,   2.6, 2.1, .6,  21, .82, .97),
        (112, 48, 67,   2.0, 2.2, .8,  61, .89, .88),
        (150, 52, 70.5, 1.7, 2.5, .7,  38, .97, .93),
    )),
    ("exchange", (
        (116, 27, 66, 2.1, 2.1, .22,  0, .88, .90),
        (130, 27, 68, 2.1, 2.1, .22,  0, .88, .90),
        (142, 49, 64, 2.6, 1.8, .70, 28, .82, .94),
    )),
    ("blocked", (
        (116, 19, 63, 1.7, 1.7, .5,  0, .92, .96),
        (126, 43, 65, 1.8, 1.7, .6,  0, .91, .93),
        (145, 12, 68, 2.3, 1.8, .8, 43, .87, .95),
    )),
    ("readout", (
        (100, 24, 69.5, 2.2, 1.6, .5,  12, .86, .88),
        (127, 12, 63.5, 2.0, 2.8, .7,  67, .91, .92),
        (143, 45, 72,   1.7, 1.9, .6, -38, .83, .90),
    )),
    ("misplaced", (
        (107, 28, 67, 2.0, 2.1, .8,   5, .86, .97),
        (143, 48, 71, 1.8, 2.4, .9, -15, .92, .87),
    )),
    ("noisy", (
        (103, 12, 71.5, 2.2, 2.6, .7,  44, .80, .92),
        (144, 19, 60,   2.1, 2.3, .7, -22, .62, .47),
        (116, 47, 82,   2.3, 1.7, .8, -20, .70, .63),
        (141, 49, 68.5, 1.7, 1.8, .8,  30, .55, .48),
    )),
    ("unchanged", ()),
    ("appearance", ()),
    ("layers", (
        (115, 28, 64,   4.2, 1.4, 1.1,  35, .83, .88),
        (119, 30, 73.5, 2.5, 2.3, 1.4, -26, .87, .05),
        (132, 29, 82,   1.5, 3.5, 1.0, -20, .84, .93),
        (145, 47, 68,   3.6, 1.6, 1.3,  51, .77, .80),
    )),
)


def background(rng):
    j, i = np.mgrid[:8, :16].reshape(2, -1)

    def uniform(lo, hi):
        return rng.uniform(lo, hi, i.size)

    return np.column_stack((
        60.0 + 6.25 * i + uniform(-1.8, 1.8),
        3.5 + 8.0 * j + uniform(-1.7, 1.7),
        uniform(48.5, 54.5),
        uniform(1.4, 4.2), uniform(1.4, 4.2), uniform(.5, 1.6),
        uniform(-90, 90), uniform(.23, .68), uniform(.07, .35),
    ))


def to_field(rows):
    n = len(rows)
    d = rows[:, 2]
    if not np.all((48 <= d) & (d <= 88)):
        raise ValueError("disparity outside the nominal interval")
    xyz = K.inverse(rows[:, :2], d)
    half_angle = np.deg2rad(rows[:, 6]) * .5
    zero = np.zeros(n)
    data = dict(
        xyz=xyz,
        scale=rows[:, 3:6] * xyz[:, 2:3] / [K.fx, K.fy, K.fx],
        quat=np.column_stack((np.cos(half_angle), zero, zero, np.sin(half_angle))),
        alpha=rows[:, 7].copy(), gray=rows[:, 8].copy(),
        id=np.arange(n, dtype=np.int64), parent=np.full(n, -1, np.int64),
        born=np.zeros(n, dtype=np.int64),
    )
    field.validate(data)
    if tuple(data) != tuple(field.KEYS):
        raise ValueError("unexpected field interface")
    return data


def render(data, eye, offset):
    """Use exact center order and evaluate every footprint on the full grid."""
    p = data["xyz"] - [eye * K.base, 0., 0.]
    mu = K.project(p) + offset
    z = p[:, 2]
    jac = np.zeros((len(p), 2, 3))
    jac[:, 0, 0] = K.fx / z
    jac[:, 1, 1] = K.fy / z
    jac[:, :, 2] = -p[:, :2] * [K.fx, K.fy] / z[:, None]**2
    cov = field.covariance(data["quat"], data["scale"])
    cov2 = jac @ cov @ jac.transpose(0, 2, 1) + .30 * np.eye(2)
    precision = np.linalg.inv(cov2)
    y, x = np.mgrid[:K.height, :K.width]
    trans = np.ones(x.shape)
    image = np.zeros(x.shape)
    for i in np.lexsort((data["id"], z)):
        a = precision[i]
        dx, dy = x - mu[i, 0], y - mu[i, 1]
        q = a[0, 0] * dx**2 + (a[1, 0] + a[0, 1]) * dx * dy + a[1, 1] * dy**2
        alpha = np.where(q <= 16., data["alpha"][i] * np.exp(-.5 * q), 0.)
        image += trans * alpha * data["gray"][i]
        trans *= 1. - alpha
    return image + .2 * trans


def check_centers(added, old, positive):
    u, v, d = added[:, :3].T
    if not np.all((0 <= u - d) & (u < K.width) & (0 <= v) & (v < K.height)):
        raise ValueError("target outside common view")
    if not positive:
        return
    if (len(d) < 3 or not np.all((96 <= u) & (u <= 150) & (8 <= v) & (v <= 55))
            or not np.all(2 * d == np.rint(2 * d)) or min(d) <= max(old[:, 2])
            or min(added[:, 8]) <= max(old[:, 8]) + .4):
        raise ValueError("bad positive control")
    a, b = np.triu_indices(len(d), 1)
    for x in (u, u - d):
        if np.min(np.hypot(x[a] - x[b], v[a] - v[b])) < 20.:
            raise ValueError("positive targets too close")


def build(index, seed, kind, rows):
    rng = np.random.Generator(np.random.PCG64(seed))
    old = background(rng)
    if kind == "blocked":
        old[:2] = ((116, 19, 86, 6.0, 5.6, 1., 8, .995, .12),
                   (146, 43, 85, 6.0, 5.6, 1., 2, .995, .10))
    if kind == "misplaced":
        old[0] = (107, 28, 86, 4.5, 4., 1., 15, .96, .62)

    true_old = old.copy()
    if kind == "misplaced":
        true_old[0, 0] = 133.
    if kind == "appearance":
        true_old[[27, 71, 92, 110], 8] = [.89, .92, .96, .86]

    added = np.asarray(rows, dtype=np.float64).reshape(-1, 9)
    check_centers(added, old, index < 4)
    scene = to_field(np.vstack((true_old, added)))
    right_offset = (.6, -.8) if kind == "readout" else (0., 0.)
    images = np.stack((render(scene, 0, (0., 0.)), render(scene, 1, right_offset)))
    if kind == "noisy":
        images += rng.normal(0., .055, images.shape)
        np.clip(images, 0., 1., out=images)
    if images.shape != (2, 64, 160) or not np.all((0 <= images) & (images <= 1)):
        raise ValueError("bad images")
    return dict(images=images, **to_field(old)), dict(
        targets=added[:, :3].copy(), kind=np.asarray(kind, dtype=np.str_),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_dir", type=Path, metavar="NEW_DIR")
    root = parser.parse_args().new_dir
    if len(CASES) != 12 or len(set(SEEDS)) != 12:
        raise ValueError("case list changed")
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    (root / "truth").mkdir()
    for i, (seed, (kind, rows)) in enumerate(zip(SEEDS, CASES, strict=True)):
        inputs, truth = build(i, seed, kind, rows)
        name = f"{i:02d}.npz"
        np.savez(root / "inputs" / name, **inputs)
        np.savez(root / "truth" / name, **truth)


if __name__ == "__main__":
    main()
