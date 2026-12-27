"""Constants from E029 pit_forward/audit.json, A0 only. Metres in local E,N,U."""
import numpy as np

SUN = np.array([[.4327264677384498, .7106218915704832, .5547651136646867],
                [.4007787290837483, .7219341001508582, .5640811691178726]])
VIEW = np.array([[.3560958147271338, -.021123786759167026, .9342106595231998],
                 [-.37554020546064776, .014266345347897476, .9266962962443461]])
T = VIEW[:, :2]/VIEW[:, 2:]
D = T[0] - T[1]
ORIGIN = np.array([[127.73, 127.21], [127.19, 127.66]])
PITCH = .625
SIZE = 256
WIDTHS = (128, 64)
AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
ANCHORS = np.array([(e, n) for axis in AXES for n in axis for e in axis], dtype=float)/64
PARTS = (slice(0, 49), slice(49, 85))


def need(ok, reason):
    if not np.all(ok):
        raise ValueError(reason)


def project(view, xy, z):
    return ORIGIN[view] + (xy - T[view]*np.asarray(z)[..., None])*[-1/PITCH, 1/PITCH]


def neighbors(uv):
    need((uv >= 0.) & (uv <= SIZE - 1), "outside detector")
    x, y = np.moveaxis(uv, -1, 0)
    j, r = np.floor(x).astype(int), np.floor(y).astype(int)
    k, s = np.ceil(x).astype(int), np.ceil(y).astype(int)
    return np.stack((r*SIZE+j, r*SIZE+k, s*SIZE+j, s*SIZE+k), axis=-1)


def support():
    """Common geometric address domain. No observations, shape family or chosen height here."""
    result, proofs = [], []
    for v in (0, 1):
        keep = []
        for width in WIDTHS:
            xy = ANCHORS*(width/2)
            uv = project(v, xy[:, None, :], np.arange(-176, 177)/8)
            idx = neighbors(uv)
            sets = [np.unique(idx[s]) for s in PARTS]
            need(not np.intersect1d(*sets).size, "phases reuse native support")
            keep += sets
            proofs.append(dict(view=v+1, width=width, distinct=list(map(len, sets)),
                               overlap=0, margin_px=float(min(uv.min(), SIZE-1-uv.max()))))
        result.append(np.unique(np.concatenate(keep)))
    return result, proofs
