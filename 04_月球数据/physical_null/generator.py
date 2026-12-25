"""Purely artificial E010 stereo. Analytic surfaces and radiance, no raster source."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr

WIDTH_M = 6.
LIGHT = (.8, .4)  # components along and across the nominal epipolar line per m of rise
STRENGTH = {"null": 0., "weak": .02, "pit": 1.}


@dataclass(frozen=True)
class Sensor:
    """Convolve irradiance with a Gaussian PSF, then integrate a unit square pixel."""
    n: int
    samples: int
    psf_px: float

    def rule(self):
        r = math.ceil(.5 + 7*self.psf_px)
        count = (2*r+1)*self.samples
        t = (np.arange(count)+.5)/self.samples-r-.5
        # The exact Gaussian mass over a pixel, evaluated at midpoint quadrature nodes.
        w = ndtr((.5-t)/self.psf_px) - ndtr((-.5-t)/self.psf_px)
        nodes = (np.arange((self.n+2*r)*self.samples)+.5)/self.samples - r - self.n/2
        return nodes, w/w.sum()

    def integrate(self, values, weights):
        def axis(a):
            strips = np.lib.stride_tricks.sliding_window_view(a, len(weights), axis=-1)
            return np.einsum("...j,j->...", strips[:, ::self.samples], weights, optimize=False)
        return axis(axis(values).T).T.copy()


def shape(s, t):
    """Unit-depth radial Gaussian pit and its horizontal gradient in metres."""
    inv = 1./WIDTH_M**2
    f = -np.exp(-.5*inv*(s*s+t*t))
    return f, -s*inv*f, -t*inv*f


def intersect(s0, t0, a, b, depth):
    """For each detector ray, solve h = depth*f(s0-a*h,t0-b*h)."""
    h = np.zeros_like(s0)
    for _ in range(12):
        s, t = s0-a*h, t0-b*h
        f, fs, ft = shape(s, t)
        residual = h-depth*f
        denom = 1.+depth*(a*fs+b*ft)
        worst = float(np.max(np.abs(residual)))
        if worst <= 2.e-13:
            return s, t, h, f, fs, ft, f/denom, worst
        h -= residual/denom
    raise ArithmeticError("ray intersection did not converge")


def reflectance(s, t, phase, strength):
    """Analytic material pattern and its two horizontal partial derivatives."""
    k = 2*np.pi/np.array([7.3, 16.4, 8.1, 27., 5.8, 12.7])
    p, q = k[0]*t+phase[0], k[1]*t+phase[1]
    r = .17 + .045*np.sin(p) + .027*np.cos(q)
    rt = .045*k[0]*np.cos(p) - .027*k[1]*np.sin(q)
    if not strength:
        return r, 0., rt
    u = k[2]*s+k[3]*t+phase[2]
    v = k[4]*s-k[5]*t+phase[3]
    r += strength*(.039*np.cos(u)+.023*np.sin(v))
    ru, rv = -.039*strength*np.sin(u), .023*strength*np.cos(v)
    return r, k[2]*ru+k[4]*rv, rt+k[3]*ru-k[5]*rv


def transmission(s, t, h, ds, dt, dh):
    """Fixed elevated light stop. Opaque inside 1.5 m, transparent past 5 m."""
    p, q = LIGHT
    x, y = s-p*h, t-q*h
    span = 5.**2 - 1.5**2
    u = np.clip((x*x+y*y-1.5**2)/span, 0., 1.)
    du = 2.*(x*(ds-p*dh)+y*(dt-q*dh))/span
    # The polynomial derivative is zero on both clipped plateaus.
    return u**3*(10.+u*(-15.+6.*u)), 30.*u*u*(1.-u)**2*du


def radiance(hit, a, b, phase, strength, depth, light, shadow):
    """View-independent emitter mixed with directional diffuse reflection."""
    s, t, h, f, fs, ft, dh, _ = hit
    ds, dt = -a*dh, -b*dh
    r, rs, rt = reflectance(s, t, phase, strength)
    dr = rs*ds+rt*dt
    if not light:
        return r, dr
    # Differentiate the unit normal along the moving hit point.
    z = 1./WIDTH_M**2
    gs, gt = depth*fs, depth*ft
    ff = -depth*z*f
    dot = (s*ds+t*dt)*z
    dgs = fs + ff*(ds-s*dot)
    dgt = ft + ff*(dt-t*dot)
    p, q = LIGHT
    inv = 1./np.sqrt(1.+gs*gs+gt*gt)
    diffuse = (1.-p*gs-q*gt)*inv
    ddiffuse = -(p*dgs+q*dgt)*inv - diffuse*(gs*dgs+gt*dgt)*inv**2
    if shadow:
        mask, dm = transmission(s, t, h, ds, dt, dh)
        ddiffuse = ddiffuse*mask + diffuse*dm
        diffuse *= mask
    gain = 1.-light + light*diffuse
    return r*gain, dr*gain + r*light*ddiffuse


def scene(seed=1701, angle=0., kind="null", n=57, spacing=1.5, *, half_angle_deg=20.,
          relief_m=2., skew_deg=0., row_bias_px=0., light=0., shadow=False,
          samples=4, psf_px=.55, derivative=True):
    """Return two images and the exact analytic pit on an east/south reference grid.

    angle in degrees goes from +column to +row. The second view may deviate by
    skew_deg. Projection in pixel centres:
    (col,row) = (n-1)/2 + ((east,south) + slope[i]*height_m)/spacing + offset_px[i].
    All derivatives refer to signed pit depth relief_m, holding material fixed.
    """
    if not isinstance(n, int) or not (49 <= n <= 65 and n % 2):
        raise ValueError("n must be odd and in 49..65")
    if not isinstance(samples, int) or not 1 <= samples <= 24:
        raise ValueError("samples per axis must be an integer in 1..24")
    if kind not in STRENGTH or not 1. <= spacing <= 2. or not .2 <= psf_px <= 1.:
        raise ValueError("kind, spacing or PSF outside development range")
    if not (0. <= light <= 1. and (light or not shadow)):
        raise ValueError("shadow needs directional illumination")
    if not (0. <= half_angle_deg <= 30. and abs(relief_m) <= 4. and abs(row_bias_px) <= 3.
            and abs(skew_deg) <= 10. and math.isfinite(angle)):
        raise ValueError("camera or surface outside development range")

    sensor = Sensor(n, samples, psf_px)
    nodes, weights = sensor.rule()
    phase = np.random.default_rng(seed).uniform(0., 2*np.pi, 4)
    # Work in a common epipolar frame. Exactly zero transverse slope for aligned cameras.
    theta = math.radians(angle % 360.)
    c, d = math.cos(theta), math.sin(theta)
    tilt = math.tan(math.radians(half_angle_deg))
    delta = math.radians(skew_deg)
    ab = [(tilt, 0.), (-tilt*math.cos(delta), -tilt*math.sin(delta))]
    slopes = np.array([(c*a-d*b, d*a+c*b) for a, b in ab])
    offsets = np.array([[0., 0.], [0., row_bias_px]])
    images, derivatives, errors = [], [], []
    for (a, b), (col, row) in zip(ab, offsets, strict=True):
        x = spacing*(nodes[None, :]-col)
        y = spacing*(nodes[:, None]-row)
        hit = intersect(c*x+d*y, -d*x+c*y, a, b, relief_m)
        intensity, deriv = radiance(hit, a, b, phase, STRENGTH[kind], relief_m, light, shadow)
        images.append(sensor.integrate(intensity, weights))
        if derivative:
            derivatives.append(sensor.integrate(deriv, weights))
        errors.append(hit[-1])
        del hit, intensity, deriv

    axis = spacing*(np.arange(n)-n//2)
    f = shape(axis[None, :], axis[:, None])[0]
    out = dict(image=np.stack(images), height_m=relief_m*f, slope=slopes,
               offset_px=offsets, spacing_m=float(spacing), max_hit_residual_m=max(errors))
    if derivative:
        out.update(dimage_drelief=np.stack(derivatives), dheight_drelief=f)
    return out


def pair(seed=1701, angle=0., kind="null", **kwargs):
    """Same material and cameras, two independent renders for a plane and a 2 m pit."""
    return tuple(scene(seed, angle, kind, relief_m=h, **kwargs) for h in (0., 2.))
