"""Only development-generating functions and newly registered synthetic cases."""
import numpy as np
from anisotropic_control.surface import Surface, SLOPES, X, Y
from oblique_control.synthetic import Scene

BLOCKS = {"dev": [(3121, 4117)], "new": [(v, v) for v in (110503, 110531, 110567)]}
HARMONIC = dict(flat="rich", cross="low", diag="diagonal", alias="alias", rich="rich",
                twin="rich", short="rich", tilt="tilt", cliff="fold")
BOWLS = dict(dark="null", noise="noise", weak="weak", pit="pit", fine="pit", wall="fold")
CASES = [*HARMONIC, *BOWLS]


def harmonic(seed, name):
    a = Scene(seed, {"diag": "45", "tilt": "skew"}.get(name, "33.37"), HARMONIC[name])
    if name == "flat":
        a.terms = [(0., a.e, 0.)]
    if name == "short":
        a.s *= .1
    return a


def inputs(block, name):
    if name in HARMONIC:
        a = harmonic(block[0], name)
        im = a.reference()[0]
        if name == "short":
            im += np.random.default_rng([block[0], 801]).normal(0., .005, im.shape)
        z, s = a.initial(), a.s
    else:
        a = Surface(block[1], BOWLS[name])
        im = a.observe(a.reference()[0])
        # Only the quantized synthetic measurement is delivered to the solvers.
        z = np.rint(10*a.height(X, Y))/10 if name == "fine" else a.sample()[3]
        s = SLOPES.copy()
    return im.astype(np.float32), z.astype(np.float32), s.copy()


def reference_for_scoring(block, name):
    if name in HARMONIC:
        z = harmonic(block[0], name).fields()[0]
        if name == "twin":
            z = np.full(z.shape, .63)
        return z, None
    a = Surface(block[1], BOWLS[name])
    return a.height(X, Y), None if name == "wall" else a.radial(X, Y)
