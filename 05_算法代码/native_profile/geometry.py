"""Pack only reference-shell locations. Camera imports stay out of the estimator."""
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _freeze(a):
    a = np.array(a, dtype=np.float64, copy=True, order="C")
    require(a.shape == (2, 6400, 3, 2) and np.isfinite(a).all(), "shell samples")
    a.flags.writeable = False
    return a


def seal_frames(frames):
    """Extract independently owned A-grid numbers, without copying a view or metadata."""
    frames = tuple(frames)
    require(len(frames) == 2, "two frames")
    out = []
    for f in frames:
        require(f.n == 1600 and f.u.shape == f.v.shape == (6400,), "full central A crop")
        u, v = pixels()
        require(np.array_equal(f.u, u) and np.array_equal(f.v, v), "subpixel order")
        out.append(np.stack([np.column_stack(f.at_height(h)) for h in (-3., 0., 3.)], axis=1))
    return _freeze(out)


def pixels():
    y, x = np.mgrid[28:68, 28:68]
    return ((x.reshape(-1, 1)+np.array([-.25, .25, -.25, .25])).ravel(),
            (y.reshape(-1, 1)+np.array([-.25, -.25, .25, .25])).ravel())


def make_geometry(cameras=None):
    """One-time, image-free preparation for E029 primary A, in detector order."""
    from repeat_projection import build, intersect
    from repeat_projection._source import geometry as geo
    if cameras is None:
        cameras = build("primary", "A")
    cameras = tuple(cameras.values()) if hasattr(cameras, "values") else tuple(cameras)
    require(tuple(c.pid for c in cameras) == tuple(geo.identifiers("primary", "A")), "A pair order")
    lon, lat = np.deg2rad(geo.coordinates("primary", 0., 0.))
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.cos(lon)*np.sin(lat), -np.sin(lon)*np.sin(lat), np.cos(lat)])
    col, row = pixels()
    samples = []
    for camera in cameras:
        u, v, _, ok = camera.project(0., 0.)
        require(ok, "anchor projection")
        x, y = col+int(np.floor(u+.5))-48, row+int(np.floor(v+.5))-48
        planes = []
        for h in (-3., 0., 3.):
            xyz, valid = intersect(camera, x, y, h)
            require(valid.all(), "shell mask")
            planes.append(np.column_stack([xyz@east, xyz@north])*geo.R/(geo.R+h))
        samples.append(np.stack(planes, axis=1))
    return _freeze(samples)


class Rays:
    """Quadratic interpolation in radial height and implicit intersection derivative."""
    def __init__(self, geometry, width, center):
        require(type(geometry) is np.ndarray and geometry.dtype == np.float64 and
                geometry.shape == (2, 6400, 3, 2) and np.isfinite(geometry).all(), "geometry")
        width = float(width)
        center = np.asarray(center, float)
        require(np.isfinite(width) and width > 0. and center.shape == (2,) and
                np.isfinite(center).all(), "width or center")
        self.beta = 1./width**2
        self.cx, self.cy = center
        left, mid, right = geometry.reshape(-1, 3, 2).transpose(1, 2, 0).copy()
        self.x, self.y = mid
        self.a, self.b = (right-left)/6.
        self.u, self.v = (left+right-2.*mid)/18.
        bound = np.max(np.hypot(abs(self.a)+6*abs(self.u), abs(self.b)+6*abs(self.v)))
        require(3.*bound/(width*np.sqrt(np.e)) < .95, "no unique intersection bound")
        self.base = np.exp(-.5*self.beta*((self.x-self.cx)**2+(self.y-self.cy)**2))

    def intersect(self, d):
        h = -d*self.base
        for _ in range(8):
            x = self.x+h*(self.a+h*self.u)
            y = self.y+h*(self.b+h*self.v)
            sx = self.a+2*h*self.u
            sy = self.b+2*h*self.v
            dx, dy = x-self.cx, y-self.cy
            t = np.exp(-.5*self.beta*(dx*dx+dy*dy))
            p = d*self.beta*t*dx
            q = d*self.beta*t*dy
            den = 1.-p*sx-q*sy
            diff = h+d*t
            if np.max(abs(diff)) < 2.e-12:
                break
            h = np.clip(h-diff/den, -3., 3.)
        else:
            raise ArithmeticError("intersection failed")
        dh = -t/den
        xp, yp = sx*dh, sy*dh
        pp, qp = -self.beta*(dh*dx+h*xp), -self.beta*(dh*dy+h*yp)
        return x, y, p, q, xp, yp, pp, qp
