"""Independent E000 v1 forward calculation. No imports from lunargs."""
import numpy as np


def blur(image, sigma, mode):
    if sigma == 0:
        return image.copy()
    r = int(4*sigma + 0.5)
    weight = np.exp(-.5 * (np.arange(-r, r+1) / sigma)**2)
    weight /= weight.sum()
    for axis in (0, 1):
        pads = [(0, 0)] * image.ndim
        pads[axis] = (r, r)
        shifted = np.moveaxis(np.pad(image, pads, mode=mode), axis, 0)
        image = np.moveaxis(sum(w * shifted[i:i+image.shape[axis]]
                                for i, w in enumerate(weight)), 0, axis)
    return image


class Reconstruction:
    """Rebuild the two noiseless templates, not an inverse terrain estimator."""
    def __init__(self, cfg, seed, diameter):
        self.n, self.pitch = cfg["n"], cfg["gsd_m"]
        self.k, self.sigma = cfg["subpixels"], cfg["detector_sigma_px"]
        self.r = diameter / 2
        self.height = cfg["depth_ratio"] * diameter
        rng = np.random.default_rng(seed)
        tex = blur(rng.standard_normal((3*self.n, 3*self.n)), .8, "wrap")
        self.tex = np.clip(.5 + .5*cfg["texture_sd"]*tex/tex.std(), .25, .67)
        self.x0, self.y0 = self.pitch * rng.uniform(-.65, .65, 2)
        self.el = np.deg2rad(cfg["sun_elevation_deg"])
        self.az = np.deg2rad(-27.)
        self.u, self.v = self.grid(self.k)

    def grid(self, k):
        row = ((np.arange(self.n*k)+.5)/k - self.n/2)*self.pitch
        return np.meshgrid(row, row)

    def radius(self, x, y):
        return np.hypot(x-self.x0, y-self.y0)/self.r

    def profile(self, r):
        rim = .09*np.exp(-.5*((r-1)/.14)**2)
        return self.height*(rim - np.clip(1-r*r, 0, None)**2)

    def depth(self):
        r = self.radius(*self.grid(1))
        z = self.profile(r)
        rim, floor = z[(.86 <= r) & (r <= 1.1)], z[r <= .25]
        if not rim.size or not floor.size:
            raise ValueError("empty measurement region")
        return float(np.median(rim) - np.median(floor))

    def sample(self, x, y):
        # Manual periodic bilinear interpolation on the texture raster.
        size = len(self.tex)
        sy, sx = y/self.pitch + (size-1)/2, x/self.pitch + (size-1)/2
        i, j = np.floor(sy).astype(int), np.floor(sx).astype(int)
        return sum(wy*wx*self.tex[(i+di) % size, (j+dj) % size]
                   for di, wy in enumerate((1-(sy-i), sy-i))
                   for dj, wx in enumerate((1-(sx-j), sx-j)))

    def frame(self, angle, pit):
        a = np.deg2rad(angle)
        flat = self.u / np.cos(a)
        x, y = flat, self.v
        if pit:
            # Contraction iteration, independent of the Newton derivative.
            for _ in range(40):
                xn = flat + np.tan(a)*self.profile(self.radius(x, y))
                change = np.max(np.abs(xn-x))
                x = xn
                if change < 2.e-13:
                    break
            else:
                raise ArithmeticError("fixed point did not converge")
        r = self.radius(x, y)
        slope = self.height/self.r * (
            4*r*np.maximum(0., 1-r*r) -
            .09*(r-1)*np.exp(-.5*((r-1)/.14)**2)/.14**2)
        direction = np.arctan2(y-self.y0, x-self.x0)
        slope = np.where(r == 0, 0., slope)
        incidence = np.sin(self.el) - np.cos(self.el)*slope*np.cos(direction-self.az)
        # At design sun both hypotheses use the same radiance function at their own x.
        rad = self.sample(x, y)*np.maximum(0., incidence)/np.hypot(1., slope)
        out = rad.reshape(self.n, self.k, self.n, self.k).mean(axis=(1, 3))
        return blur(out, self.sigma, "symmetric")

    def pair(self, half_angle):
        return tuple(np.stack([self.frame(a, pit) for a in (-half_angle, half_angle)])
                     for pit in (True, False))
