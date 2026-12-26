"""Independent ray intersection on a sloping, undulating analytic surface."""
import numpy as np
from scipy.ndimage import gaussian_filter


def field(x, y, base, ripple=True):
    if not ripple:
        return np.zeros_like(x) + base
    return base + .023*x - .012*y + .31*np.sin(.27*x+.19*y) + .16*np.cos(.47*y-.11*x)


def simulate(angles, pitch, base, *, shape=(40, 64), sigmas=(.55, .85),
             offsets=(.35, -.45), gain=1.06, noise=.003, ripple=True):
    """Box-integrated continuous radiance, then detector blur and read noise."""
    h, w = shape
    k = 3
    axis = lambda n, scale: (np.arange(n*scale) - (n*scale-1)/2)*pitch/scale
    u, y = np.meshgrid(axis(w, k), axis(h, k))
    images = []
    rng = np.random.default_rng(74)
    for i, a in enumerate(np.deg2rad(angles)):
        c, s = np.cos(a), np.sin(a)
        x = (u - offsets[i]*pitch + s*base)/c
        for _ in range(80):
            x = (u - offsets[i]*pitch + s*field(x, y, base, ripple))/c
        error = x*c - field(x, y, base, ripple)*s + offsets[i]*pitch - u
        if np.max(np.abs(error)) > 1.e-9:
            raise ValueError("outside analytic intersection domain")
        radiance = (.42 + .08*np.sin(1.1*x+.11*y) + .06*np.cos(.59*x+.48*y)
                    + .05*np.sin(1.91*x-.3*y) + .035*np.cos(.24*x-.87*y))
        image = gaussian_filter(radiance.reshape(h, k, w, k).mean(axis=(1, 3)), sigmas[i])
        images.append(image*(gain if i else 1.) + rng.normal(0., noise, image.shape))
    x, y0 = np.meshgrid(axis(w, 1), axis(h, 1))
    return np.asarray(images, dtype="f4"), field(x, y0, base, ripple)
