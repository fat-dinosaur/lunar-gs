"""Generate the eight fixed R394 fixtures in a fresh directory."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / '05_算法代码' / 'ellipsoid_gs'))
import field

RIG = field.Rig(160, 56, 180., 180., 79.5, 27.5, .36)


@dataclass(frozen=True)
class Spot:
    u: float
    v: float
    d: float
    width: float  # major standard deviation in units of Z / fx metres
    roll: float   # degrees
    alpha: float
    gray: float


@dataclass(frozen=True)
class Case:
    kind: str
    extra: tuple[Spot, ...]
    # Original spot, followed by its new gray value. None removes the old spot.
    edits: tuple[tuple[Spot, float | None], ...] = ()


S = Spot
CASES = (
    Case('separate', (
        S(103.6, 16.75, 55.4, 2.25, 21, .86, .92),
        S(137.4, 38.2, 81.2, 2.02, -32, .91, .89))),
    Case('separate_three', (
        S(143.25, 16.15, 59.75, 2.1, 32, .93, .9),
        S(112.25, 38.5, 74.5, 2.35, -43, .81, .96),
        S(137.5, 39.5, 64.5, 1.95, 53, .88, .86))),
    Case('two_orders', (
        S(115.25, 17.5, 60.25, 2.2, -16, .89, .95),
        S(141.25, 38, 76.5, 2.1, 33, .9, .88)), (
        (S(113.25, 17.5, 79.75, 2.4, 28, .85, .48), .48),
        (S(123.5, 38, 58.75, 2.3, -42, .78, .57), .57))),
    Case('false_front', (
        S(121.4, 17.5, 62.5, 2.2, 27, .84, .94),
        S(104.75, 38.3, 65.5, 2.15, -36, .91, .87)), (
        (S(121.4, 17.5, 83.5, 2.45, 19, .95, .82), None),
        (S(121.5, 38.3, 82.25, 2.35, -24, .96, .85), None))),
    Case('two_screens', (
        S(121, 17.5, 61, 1.95, -34, .88, .95),), (
        (S(121, 17.5, 82, 2.7, 32, .91, .66), .66),
        (S(137, 17.5, 77, 2.55, -26, .89, .58), .58))),
    Case('ambiguous_pairs', (
        S(113.7, 17.2, 68, 2.15, 24, .86, .91),
        S(126.7, 17.2, 68, 2.15, 24, .86, .91),
        S(134, 37.4, 65.5, 2.25, -25, .83, .81),
        S(138.25, 38.5, 68.75, 2.32, 41, .85, .91))),
    Case('appearance_only', (), (
        (S(108.2, 16.9, 59.8, 2.2, 24, .87, .16), .92),
        (S(140.7, 17.7, 73.7, 2.14, -35, .83, .88), .21),
        (S(125.1, 39.1, 67.2, 2.3, 31, .92, .23), .81))),
    Case('mixed', (
        S(108.5, 17.75, 54.5, 2.15, 37, .93, .81),
        S(138.5, 38.25, 79.5, 2.3, -24, .87, .95)), (
        (S(133.5, 17.75, 76, 2.34, -23, .86, .22), .87),
        (S(135, 38.25, 55.5, 2.21, 34, .92, .9), .32))),
)


def pack(rows):
    ids, spots = zip(*rows, strict=True)
    uv = np.array([(s.u, s.v) for s in spots], dtype=np.float64)
    xyz = RIG.inverse(uv, np.array([s.d for s in spots], dtype=np.float64))
    scale = (xyz[:, 2] / RIG.fx * [s.width for s in spots])[:, None] * [1., .79, .46]
    angles = [(14., -11., s.roll) for s in spots]
    rot = Rotation.from_euler('xyz', angles, degrees=True).as_quat()[:, [3, 0, 1, 2]]
    data = dict(xyz=xyz, scale=scale, quat=rot, alpha=[s.alpha for s in spots],
                gray=[s.gray for s in spots], id=ids, parent=[-1]*len(ids), born=[0]*len(ids))
    f = {k: np.asarray(data[k], dtype=np.float32 if k in field.KEYS[:5] else np.int64)
         for k in field.KEYS}
    field.validate(f)
    return f


def fields(index, case):
    rng = np.random.Generator(np.random.PCG64(39400 + index))
    edits = list(case.edits)
    for j in range(24 - len(edits)):
        u = 92. + 8.7*(j // 3) + rng.uniform(-2., 2.)
        v = (5., 27.5, 50.)[j % 3] + rng.uniform(-1.35, 1.35)
        s = S(u, v, rng.uniform(49., 85.), rng.uniform(1.45, 1.78),
              rng.uniform(-80., 80.), rng.uniform(.52, .89), rng.uniform(.24, .84))
        edits.append((s, s.gray))
    ordered = [edits[j] for j in rng.permutation(len(edits))]
    old = pack([(i, s) for i, (s, _) in enumerate(ordered)])
    retained = [(i, replace(s, gray=g)) for i, (s, g) in enumerate(ordered) if g is not None]
    truth = pack(retained + list(enumerate(case.extra, start=len(ordered))))
    target = np.flatnonzero(truth['id'] >= len(ordered)).astype(np.int64)
    if len(target) != len(case.extra):
        raise ValueError('invalid target rows')
    return old, truth, target


def render(f):
    # Composite every kernel at every integer pixel, without alpha caps or early exit.
    xyz = f['xyz'].astype(np.float64)
    cov = field.covariance(f['quat'].astype(np.float64), f['scale'].astype(np.float64))
    order = np.lexsort((f['id'], xyz[:, 2]))
    y, x = np.indices((RIG.height, RIG.width), dtype=np.float64)
    images = np.zeros((2, *x.shape), dtype=np.float64)
    for eye in range(2):
        centers = xyz - [eye * RIG.base, 0., 0.]
        uv = RIG.project(centers)
        t = np.ones_like(x)
        for i in order:
            a, b, z = centers[i]
            jac = np.array([[RIG.fx, 0., -RIG.fx*a/z],
                            [0., RIG.fy, -RIG.fy*b/z]]) / z
            inv = np.linalg.inv(jac @ cov[i] @ jac.T + .3*np.eye(2))
            dx, dy = x - uv[i, 0], y - uv[i, 1]
            q = inv[0, 0]*dx*dx + (inv[0, 1]+inv[1, 0])*dx*dy + inv[1, 1]*dy*dy
            alpha = float(f['alpha'][i]) * np.where(q <= 16., np.exp(-.5*q), 0.)
            images[eye] += t * alpha * float(f['gray'][i])
            t *= 1. - alpha
    if not np.isfinite(images).all() or images.min() < 0. or images.max() > 1.:
        raise ValueError('invalid image')
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_dir', type=Path)
    root = parser.parse_args().new_dir
    root.mkdir(parents=True, exist_ok=False)
    for sub in ('inputs', 'truth'):
        (root / sub).mkdir()
    for index, case in enumerate(CASES):
        old, truth, target = fields(index, case)
        baseline, images = render(old), render(truth)
        if np.array_equal(baseline, images):
            raise ValueError('no image change')
        for s in case.extra:
            if not (96 <= s.u <= 149 and 7 <= s.v <= 48 and 48 <= s.d <= 88):
                raise ValueError('target outside search region')
            if index < 2:
                for eye in range(2):
                    if baseline[eye, round(s.v), round(s.u - eye*s.d)] != 0.:
                        raise ValueError('nonempty positive control')
        name = f'{index:02d}.npz'
        np.savez(root / 'inputs' / name, images=images, **old)
        np.savez(root / 'truth' / name, target_idx=target, kind=np.asarray(case.kind), **truth)


if __name__ == '__main__':
    main()
