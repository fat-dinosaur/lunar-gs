"""Analytic strip cameras plus a textured relief renderer for frozen synthetic cases."""
from typing import NamedTuple
from wide_match import cv, np


class Ray(NamedTuple):
    center: np.ndarray
    direction: np.ndarray


class Camera:
    def __init__(self, index, rows, cols):
        self.rows, self.cols = rows, cols
        angle = np.deg2rad(4.*index)
        c, s = np.cos(angle), np.sin(angle)
        self.R = np.array([[c, -s], [s, c]])
        self.a = (-.18, .094)[index]
        self.center = np.array([(cols-1)*.5+100*index-50, (rows-1)*.5])
        self.up = np.r_[-1.7*self.a*self.R[0], 1.]

    def inside(self, x, y):
        # Camera has row coverage outside the measured strip.
        return 0 <= x < self.cols and -64 <= y < self.rows+64

    def ray(self, sample, line):
        zero = np.r_[1.7*((np.array([sample, line])-self.center)@self.R), 0.]
        return Ray(zero+self.up*150000., -self.up/np.linalg.norm(self.up))

    def project(self, east_px, north_px, h):
        x, y = self.R[0]
        return (self.center[0]+x*east_px+y*north_px+self.a*h,
                self.center[1]-y*east_px+x*north_px)


def elevation(x, y, base, kind):
    if kind == "period_only":
        return np.zeros_like(x)+base
    return base+18*np.sin(x/74+y/115)+8*np.cos(y/51-x/124)+3*np.sin(x/18)*np.cos(y/19)


def surface(cam, x, y, offset, base, kind):
    a, b = x-cam.center[0], y-cam.center[1]-offset
    c, s = cam.R[0]
    h = base
    for _ in range(9):
        u = a-cam.a*h
        east, north = c*u-s*b, s*u+c*b
        h = elevation(east, north, base, kind)
    return east, north, h


def truth(case, cams, xy):
    """Render and evaluation only. Transfer an observed crop-0 point to crop 1."""
    _, _, _, base, delta, kind = case
    w = surface(cams[0], xy[:, 0], xy[:, 1], -delta/2, base, kind)
    x, y = cams[1].project(*w)
    return np.stack([x, y+delta/2], axis=1), w[2]


def texture(rng, period=False):
    # Random multiscale albedo, sampled identically from both camera grids.
    n, m = (96, 128) if period else (832, 8192)
    z = np.zeros((n, m), np.float32)
    for step, weight in ((2, .52), (4, .63), (9, .50), (25, .30)):
        a = rng.standard_normal((n//step, m//step), dtype=np.float32)
        z += weight*cv.resize(a, (m, n), interpolation=cv.INTER_CUBIC)
    return z


def render(case, seed):
    _, rows, cols, base, delta, kind = case
    rng = np.random.default_rng(seed)
    cams = [Camera(i, rows, cols) for i in range(2)]
    pattern = texture(rng, kind == "period_only")
    yy, xx = np.indices((rows, cols), dtype=np.float32)
    images, masks = [], []
    for i, cam in enumerate(cams):
        if i and kind == "unrelated":
            pattern = texture(rng)
        u, v, h = surface(cam, xx, yy, (i-.5)*delta, base, kind)
        x, y = cam.project(u, v, h)
        if max(abs(x-xx).max(), abs(y+(i-.5)*delta-yy).max()) > .01:
            raise ValueError("nonconverged terrain renderer")
        t = cv.remap(pattern, u+pattern.shape[1]/2, v+pattern.shape[0]/2,
                     cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
        if kind == "period_mix":
            t = .6*t+np.sin(2*np.pi*u/24)+.3*np.cos(2*np.pi*v/18)
        # Synthetic directional low-angle shading and shadow fronts, no radiometric claim.
        albedo = np.clip(.54+.16*t, .05, 1.)
        gx = elevation(u+1, v, base, kind)-h
        gy = elevation(u, v+1, base, kind)-h
        light = .86+.22*gx+(.12-.08*i)*gy
        if kind == "low_sun":
            light = np.clip(.28+.76*gx+(.27-.12*i)*gy, .03, .65)
        if kind == "shadow":
            shadow = np.sin(u/66+v/38+.24*i)+np.cos(u/42-v/61+.1*i)
            light = np.where(shadow < -.35, .06, light)
        noise = 0. if kind == "period_only" else .009
        im = albedo**(1+.16*i)*light + noise*rng.standard_normal(xx.shape, dtype=np.float32)
        valid = np.ones(xx.shape, bool)
        if kind != "period_only":
            valid &= (abs(xx-cols*(.36+.24*i)) > 10) & ~((xx < 104) & (yy < 60))
        if kind == "flat":
            im.fill(.25)
        if kind == "masked" and i:
            valid.fill(False)
        im[~valid] = np.nan
        images.append(im.astype(np.float32))
        masks.append(valid)
    return (*images, *masks), cams
