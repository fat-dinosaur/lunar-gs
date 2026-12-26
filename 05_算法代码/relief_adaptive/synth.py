"""Independent procedural worlds and raw-detector rendering, never imported for prediction."""
import sys
import time
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from protocol import NAMES, verify, check

N = 49
PITCH = 2.
Y, X = np.mgrid[-24:25, -24:25]*PITCH
PRECISION = [("coarse", 1., .40), ("medium", .25, .16), ("fine", .0625, .045)]


def cases(split):
    # Fixed permutations break the association between file order and factors.
    dev = split == "dev"
    seed = 301001 if dev else 802001
    rows = []
    for i, grade in enumerate((.02, .12, .28)):
        for j, wave in enumerate((12., 24., 48.)):
            if dev and i != j:
                continue
            for rep in range(1 if dev else 2):
                for texture in ("ordinary", "hard"):
                    for prec, step, noise in PRECISION:
                        rows.append(dict(world=seed, slope=grade, wave=wave, rep=rep,
                                         texture=texture, precision=prec, step=step, noise=noise))
                seed += 1
    labels = np.random.default_rng(seed+51).permutation(len(rows))
    for i, row in zip(labels, rows):
        yield f"c{i:03d}", row


class Terrain:
    def __init__(self, row):
        g = np.random.default_rng([row["world"], 13])
        self.grade = row["slope"]
        self.wave = row["wave"]
        self.cx, self.cy = g.uniform(-4., 4., 2)
        self.rx, self.ry = g.uniform(11., 15., 2)
        self.depth = g.uniform(2.2, 3.8)
        self.theta, self.yaw, self.phase, self.az = g.uniform(-np.pi, np.pi, 4)
        self.datum = g.uniform(-5, 5)
        self.s = np.array([[-g.uniform(.28, .36), g.uniform(-.05, .01)],
                           [g.uniform(.14, .21), g.uniform(.015, .075)]])

    def radius(self, x, y):
        x, y = x-self.cx, y-self.cy
        a, b = np.cos(self.theta), np.sin(self.theta)
        return np.hypot((a*x+b*y)/self.rx, (-b*x+a*y)/self.ry)

    def z(self, x, y):
        r = self.radius(x, y)
        k = 2*np.pi/self.wave
        a, b = np.cos(self.yaw), np.sin(self.yaw)
        plane = self.datum+self.grade*(np.cos(self.az)*x+np.sin(self.az)*y)
        wave = .46*np.sin(k*(a*x+b*y)+self.phase)*np.cos(.73*k*(b*x-a*y))
        bowl = -self.depth*np.maximum(1-r*r, 0.)**2
        rim = .54*np.exp(-((r-1.)/.18)**2)
        return plane+wave+bowl+rim

    def sensor(self, row):
        # Independent observation of the surface with finite disparity precision.
        key = ["coarse", "medium", "fine"].index(row["precision"])
        rng = np.random.default_rng([row["world"], 81, key])
        noise = gaussian_filter(rng.standard_normal(X.shape), 1.1)
        step = row["step"]*PITCH/np.linalg.norm(self.s[0]-self.s[1])
        origin = rng.uniform(-.5, .5)*step
        rough = self.z(X, Y)+noise*row["noise"]/noise.std()
        return (np.round((rough-origin)/step)*step+origin).astype(np.float32)

    def intersections(self):
        # 3x3 Gauss-Legendre quadrature over each detector footprint.
        offsets, weights = np.polynomial.legendre.leggauss(3)
        a, b = np.meshgrid(offsets, offsets)
        area = np.outer(weights, weights).reshape(-1, 1, 1)/4
        u, v = X+a.reshape(-1, 1, 1), Y+b.reshape(-1, 1, 1)
        locations = []
        for e, s in self.s:
            h = np.zeros_like(u)
            for _ in range(48):
                new = self.z(u-e*h, v-s*h)
                gap = np.max(np.abs(new-h))
                h = new
                if gap < 1.e-8:
                    break
            check(gap < 1.e-7, "ray failed to settle")
            locations.append((u-e*h, v-s*h))
        return locations, area

    def render(self, row, rays):
        coords, area = rays
        hard = row["texture"] == "hard"
        rng = np.random.default_rng([row["world"], 29, int(hard)])
        # No use of matching kernels to synthesize the two camera images.
        fields = []
        for radius in (1.25, 3.4):
            t = gaussian_filter(rng.standard_normal((161, 161)), radius)
            fields.append(t/t.std())
        frames = []
        for view, (x, y) in enumerate(coords):
            t, u = (map_coordinates(f, (y+80, x+80), order=3) for f in fields)
            signal = .086*t+.042*u
            if hard:
                signal = .23*signal+.056*np.sin(2*np.pi*(x+.17*y)/6.3)
                signal *= .23+.77/(1+np.exp(-(y+.1*x)/4))
            image = .47+signal
            if view:
                image = .86*image+.035
                if hard:
                    image += .046*np.cos(x/7.4)*np.sin(y/9.2)+.035*np.tanh((x+.2*y)/4)
            grid = gaussian_filter((image*area).sum(0), .38)
            grid += rng.normal(0., .015 if hard else .006, grid.shape)
            if hard:
                i, j = rng.integers(10, 37, 2)
                grid[i:i+3, j:j+4] = np.nan
            frames.append(grid.clip(0., 1.))
        return np.asarray(frames, dtype=np.float32)


def inputs(split):
    last, texture = None, None
    for label, row in cases(split):
        if row["world"] != last:
            surface = Terrain(row)
            rays = surface.intersections()
            last, texture = row["world"], None
        if texture != row["texture"]:
            images = surface.render(row, rays)
            texture = row["texture"]
        yield label, dict(zip(NAMES, (images, surface.sensor(row), surface.s)))


if __name__ == "__main__":
    phase = sys.argv[1]
    folder = verify(phase)/"inputs"
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    for number, (label, arrays) in enumerate(inputs(phase), 1):
        np.savez(folder/(label+".npz"), **arrays)
    print(phase, number, "input triplets only, seconds", round(time.perf_counter()-start, 3))
