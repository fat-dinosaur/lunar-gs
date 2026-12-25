"""Independent harmonic images with exact Gaussian attenuation on affine branches."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

N, G = 37, 2.
SIGMA = .60
Y, X = np.mgrid[-18.:19., -18.:19.]
GRID = np.stack((X, Y), -1)
CROP = np.s_[9:-9, 9:-9]
SEEDS = {"dev": (3121,), "holdout": (4919, 5639)}
ANGLES = ("0", "15", "33", "33.37", "45", "76", "90", "skew")
DEV = ("0", "33.37", "45", "skew")
NULL = {"low": .12, "diagonal": .64, "alias": .82}
CASES = (*NULL, "rich", "tilt", "fold")


def unit(theta):
    a = np.deg2rad(theta)
    v = np.array([np.cos(a), np.sin(a)])
    v[abs(v) < 1.e-14] = 0.
    return v


def phase(r, f, p):
    return 2*np.pi*(r@f)+p


class Scene:
    def __init__(self, seed, angle, case):
        a, b = (15., 76.) if angle == "skew" else (float(angle), float(angle))
        self.s = np.stack((-.36*unit(a), .21*unit(b)))
        direction = self.s[1]-self.s[0]
        e = direction/np.linalg.norm(direction)
        n = np.array([-e[1], e[0]])
        self.e, self.n = e, n
        self.seed, self.angle, self.case = seed, angle, case
        rng = np.random.default_rng(seed)
        u = rng.uniform(-np.pi, np.pi, 5)
        self.l, self.psi = .079*e+.057*n, u[4]
        self.terms = [(.11, .111*e, u[0]), (.074, .175*n, u[1]),
                      (.059, .191*e-.071*n, u[2]), (.048, .049*e+.226*n, u[3])]
        if case in NULL:
            self.terms = [(.18, NULL[case]*n, u[0])]
        self.b = .815
        self.k = .105*e-.068*n if case == "tilt" else np.zeros(2)

    def gray(self, r):
        return .48+sum(a*np.cos(phase(r, f, p)) for a, f, p in self.terms)

    def q(self, r):
        if self.case == "fold":
            return .19+.026*(r@self.n)+3.6*np.clip((r@self.e-.6)/.54, -1, 1)
        return self.b+r@self.k

    def fields(self):
        return G*self.q(GRID), self.gray(GRID), np.cos(phase(GRID, self.l, self.psi))

    def initial(self):
        if self.case not in ("tilt", "fold"):
            return np.full((N, N), .63)
        # A separate synthetic measurement at ground nodes, not intersection data.
        rng = np.random.default_rng([self.seed, 385])
        noise = gaussian_filter(rng.standard_normal((N, N)), 1.1)
        raw = self.q(GRID)*G+.44*noise/noise.std()
        return np.rint(raw/.87)*.87+.097

    def affine(self, shift_m=0.):
        """Exact continuous sensor, physical directional derivative, inverse target."""
        images, derivatives, warped, gradients = [], [], [], []
        v = np.cos(phase(GRID, self.l, self.psi))
        for s in self.s:
            d = 1+self.k@s
            matrix = np.eye(2)-np.outer(s, self.k)/d
            r = GRID@matrix.T-s*(self.b+shift_m/G)/d

            def atten(f):
                return np.exp(-2*np.pi**2*SIGMA**2*np.sum((matrix.T@f)**2))

            img, diff, pull, grad = .48, 0., .48, 0.
            for a, f, p in self.terms:
                img += a*atten(f)*np.cos(phase(r, f, p))
                sidebands = sum(atten(f+j*self.l)*np.sin(phase(r, f+j*self.l, p+j*self.psi))
                                for j in (-1, 1))
                diff += a*np.pi*(f@s)*sidebands/(G*d)
                pull += a*atten(f)*np.cos(phase(GRID, f, p))
                grad -= a*atten(f)*2*np.pi*(f@s)*np.sin(phase(GRID, f, p))*v/(G*d)
            images.append(img)
            derivatives.append(diff)
            warped.append(pull)
            gradients.append(grad)
        return (np.stack(images), np.stack(derivatives), warped[0]-warped[1],
                gradients[0]-gradients[1], np.zeros((2, N, N), dtype=bool))

    def intersections(self, p, s):
        # Only used to synthesize a folded surface image, never for fitting.
        slope = 3.6/.54
        branches = [(.19-3.6, .026*self.n, -np.inf, -.54),
                    (.19-.6*slope, .026*self.n+slope*self.e, -.54, .54),
                    (.19+3.6, .026*self.n, .54, np.inf)]
        count = np.zeros(p.shape[:-1], int)
        top = np.full(count.shape, -np.inf)
        for b, k, lo, hi in branches:
            q = (b+p@k)/(1+s@k)
            t = (p-q[..., None]*s)@self.e-.6
            valid = (t >= lo) & (t < hi)
            top = np.maximum(top, np.where(valid, q, -np.inf))
            count += valid
        if not count.min():
            raise ArithmeticError("uncovered surface")
        return p-top[..., None]*s, count > 1

    def fold(self, samples=6):
        t = np.arange(-24*samples, 24*samples+1)/samples
        x, y = np.meshgrid(t, t)
        p = np.stack((x, y), -1)
        keep = np.s_[6*samples:-6*samples:samples, 6*samples:-6*samples:samples]
        frames, warped, masks = [], [], []
        for s in self.s:
            coords, multiple = self.intersections(p, s)
            fine = gaussian_filter(self.gray(coords), SIGMA*samples)
            frames.append(fine[keep])
            query = GRID+self.q(GRID)[..., None]*s
            uv = np.moveaxis((query+24)*samples, -1, 0)
            warped.append(map_coordinates(fine, uv[::-1], order=3))
            masks.append(multiple[keep])
        return np.stack(frames), None, warped[0]-warped[1], None, np.stack(masks)

    def reference(self):
        return self.fold() if self.case == "fold" else self.affine()
