"""Post hoc, no dataset. R273 product attenuation at an open aperture."""
import numpy as np

from solver import Camera, D, field, old


def aperture():
    # Left eye; u=12, v=1, d=4. The four frontal units project to
    # (16 +/-1, 1), (16,1 +/-1), leaving (16,1) unobstructed.
    ref = np.zeros((3, 24))
    d = np.full((3, 24, 1), 8.)
    mass = np.zeros_like(d)
    mass[1, 7] = mass[1, 9] = mass[0, 8] = mass[2, 8] = 1.
    state = old.Modes(d, np.full_like(d, .43), mass)
    query = 1, 12, np.flatnonzero(D == 4)[0]
    cam = Camera()
    cloud = old.lift(state, ref, cam)
    Tg = old.transmittance(cloud, cam, 1, "gauss")[query]
    Tb = old.transmittance(state, cam, 1, "box")[query]
    peak = field(state, np.zeros((3, 24, 25)), cam, ref, 1, "gauss")[query]
    horizontal = np.exp(-.5 / (.44**2 + .43**2))
    vertical = np.exp(-.5 / .44**2)
    product = (1 - .95 * horizontal)**2 * (1 - .95 * vertical)**2
    assert abs(Tg - product) < 1e-12  # negligible front-order tail here
    assert 0 < Tg < .5 and Tb == 1
    assert abs(horizontal - peak) < 1.e-12 and peak < .5
    print("old T_gauss, T_box, new peak", Tg, Tb, peak)


if __name__ == "__main__":
    aperture()
