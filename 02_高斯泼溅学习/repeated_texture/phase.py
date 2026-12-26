"""Bounded two-dimensional phase inversion. Units: cycles, native px, m."""

from camera import np
from itertools import product

BOUND = np.array([80.0, 2.0])
Q = np.array([[1 / 8, 0], [0, 1 / 7], [1 / 11, 1 / 13]])
EPS = 2.0e-10


def motion(g):
    return np.column_stack((g, [0.0, 1.0]))


def wrap(x):
    return (x + 0.5) % 1 - 0.5


def matrix(points, q):
    arg = 2 * np.pi * points @ q.T
    return np.column_stack((np.ones(len(points)), np.cos(arg), np.sin(arg)))


class Harmonics:
    """Unknown amplitudes/phases per band. Unknown offset, positive gains allowed."""

    def __init__(self, q, A, offsets, half=16, stride=1):
        self.m = len(q)
        self.fit = []
        self.scales = []
        self.sample = []
        self.singular = []
        coords = np.arange(-half, half + 1, stride)
        pixels = np.array(list(product(coords, repeat=2)))
        for index, (off, T) in enumerate(zip(offsets, [A, np.eye(2)])):
            points = (pixels + off) @ T.T
            X = matrix(points, q)
            s = np.linalg.svd(X, compute_uv=False)
            if len(s) < 2 * self.m + 1 or s[-1] < s[0] * 1.0e-11:
                raise ValueError(f"rank-deficient sampled harmonics in image {index}")
            C = np.linalg.pinv(X)
            self.singular.append(s[-1])
            self.sample.append(points)
            self.fit.append(C)
            self.scales.append([np.linalg.norm(C[[1 + j, 1 + self.m + j]], 2) for j in range(self.m)])

    def extract(self, obs, sigma, gamma=0.01):
        """All bands/images simultaneous, including the choice to drop a weak channel."""
        theta = []
        half = []
        for i, (C, y) in enumerate(zip(self.fit, obs, strict=True)):
            c = np.asarray(y) @ C.T
            harmonic = c[..., 1 : 1 + self.m] + 1j * c[..., 1 + self.m :]
            rad = sigma * np.sqrt(2 * np.log(2 * self.m / gamma)) * np.array(self.scales[i])
            a = np.abs(harmonic)
            theta.append(np.angle(harmonic) / (2 * np.pi))
            angle = np.arcsin(np.minimum(1.0, rad / np.maximum(a, 1e-14))) / (2 * np.pi)
            half.append(np.where(a > rad + 1.0e-14, angle, 0.5))
        return wrap(theta[1] - theta[0]), np.minimum(0.5, half[0] + half[1])


class Domain:
    """Exact branch indexing, vertex tests in floating point. Closed boxes and strips."""

    def __init__(self, M, bound=BOUND):
        self.M = np.array(M)
        self.B = np.array(bound)
        assert self.M.shape[1] == 2 and min(self.B) > 0
        self.H = np.vstack((self.M, -self.M, np.eye(2), -np.eye(2)))
        self.width = abs(self.M) @ self.B
        # A closed strip may be a line. Keep all independent supporting-line pairs.
        H = self.H
        i, j = np.triu_indices(len(H), 1)
        block = np.stack([H[i], H[j]], axis=1)
        det = abs(np.linalg.det(block))
        scale = np.prod(np.linalg.norm(block, axis=-1), axis=1)
        ok = det > 1.0e-12 * scale
        self.ids = np.stack((i[ok], j[ok]), axis=-1)
        self.inv = np.linalg.inv(block[ok])

    def solve(self, phase, err):
        phase = np.broadcast_to(phase, (len(self.M),))
        err = np.broadcast_to(err, phase.shape)
        if min(err) < 0 or max(err) > 0.5:
            raise ValueError("errors in cycles")
        if max(err) >= 0.5:
            keep = err < 0.5
            if not np.any(keep):
                return (np.zeros((1, 0), int), -self.B[None], self.B[None])
            return Domain(self.M[keep], self.B).solve(phase[keep], err[keep])
        periods = [
            range(int(np.ceil(-a - p - r - EPS)), int(np.floor(a - p + r + EPS)) + 1)
            for a, p, r in zip(self.width, phase, err)
        ]
        k = np.array(list(product(*periods)), dtype=int).reshape(-1, len(phase))
        y = k + phase
        rhs = np.column_stack((y + err, -y + err, np.tile(self.B, (len(k), 2))))
        # Every nonempty bounded polyhedron in dimension two has extreme points,
        # including singletons and line segments.
        pts = np.einsum("aij,naj->nai", self.inv, rhs[:, self.ids])
        ok = (pts @ self.H.T <= rhs[:, None, :] + EPS).all(axis=2)
        select = ok.any(axis=1)
        lower = np.where(ok[:, :, None], pts, np.inf).min(axis=1)
        upper = np.where(ok[:, :, None], pts, -np.inf).max(axis=1)
        return k[select], lower[select], upper[select]

    def separation(self, branch=False, tol=(2.0, 0.5), iterations=28):
        # Call on the parameter difference box. Nonzero integer or resolution violation.
        def possible(radius):
            k, lo, hi = self.solve(0.0, radius)
            if branch:
                return bool(np.any(k))
            return bool(np.any(hi >= tol) or np.any(-lo >= tol))

        if possible(0.0):
            return 0.0, 0.0
        l, r = 0.0, 0.5
        if not possible(0.5 - 1e-9):
            if branch:
                return 0.5 - 1e-9, None
            return 0.5 - 1e-9, 0.5
        for _ in range(iterations):
            mid = (l + r) / 2
            if possible(mid):
                r = mid
            else:
                l = mid
        return l, r


def keep_cells(M, phase, err, centres, radii):
    """Necessary test for intersection. Inputs are observed phases, no true depth.
    Supply actual covering half-widths, either (2,) or one pair per centre.
    Intersect with the visible domain separately, including partial edge cells.
    """
    M, centres, radii = map(np.asarray, (M, centres, radii))
    if np.any(radii < 0) or np.any(np.asarray(err) < 0):
        raise ValueError("negative uncertainty")
    residual = abs(wrap(centres @ M.T - phase))
    gate = np.asarray(err) + radii @ abs(M).T
    return (residual <= gate + 1.0e-12).all(axis=1), gate


def grid(M, theta, steps, err=0.005, chunk=256):
    """Report the globally best grid error and best error on the zero winding branch."""
    phase = M @ theta
    h, b = [np.linspace(-a, a, round(2 * a / d) + 1) for a, d in zip(BOUND, steps)]
    assert np.allclose([len(h) - 1, len(b) - 1], 2 * BOUND / steps, atol=1e-10, rtol=0)
    floor = [np.inf, np.inf]
    loc = [None, None]
    counts = [0, 0]
    ties = [0, 0]
    for z in range(0, len(h), chunk):
        pts = np.stack(np.meshgrid(h[z : z + chunk], b), axis=-1).reshape(-1, 2)
        diff = pts @ M.T - phase
        raw = np.max(abs(diff), axis=1)
        scores = [abs(wrap(diff)).max(axis=1), np.where(raw < 0.5, raw, np.inf)]
        for j, val in enumerate(scores):
            counts[j] += int((val <= err + 1.0e-12).sum())
            v = val.min()
            if not np.isfinite(v):
                continue
            if v < floor[j] - 1.0e-12:
                floor[j] = v
                loc[j] = pts[np.argmin(val)]
                ties[j] = 0
            if v <= floor[j] + 1.0e-12:
                ties[j] += int((abs(val - floor[j]) < 1.0e-12).sum())
    return dict(
        steps=steps,
        n=len(h) * len(b),
        best=floor[0],
        best_point=loc[0],
        nearest_true_branch=floor[1],
        true_example=loc[1],
        within_gate=counts[0],
        true_within_gate=counts[1],
        gate=err,
        global_ties=ties[0],
        radius_bound=np.max(abs(M) @ (np.asarray(steps) / 2)),
    )
