"""E036-style local shape sweep. Only detector samples, nominal geometry and width enter."""
from itertools import product
import numpy as np
from camera import ANCHORS, PARTS, WIDTHS, ORIGIN, T, PITCH, SIZE, need, neighbors, project

FAMILIES = ("F", "T", "G", "P")
COEFF = (0, -2, 2, -4, 4)
H = np.arange(-20, 21)/2
Z = np.arange(-176, 177)/8
SHAPES = [(a, b, d, basis) for a, b, d in product(COEFF, repeat=3)
          for basis in (("-",) if d == 0 else ("G", "P"))]
N = len(SHAPES)*len(H)
need(len(SHAPES) == 225 and N == 9225, "shape size")


def candidate(cid):
    i, j = divmod(int(cid), len(H))
    a, b, d, law = SHAPES[i]
    return float(H[j]), a, b, d, law


def model(cid, p, quantize=False):
    h, a, b, d, basis = candidate(cid)
    x, y = p.T
    t = x*x + y*y
    relief = a*x + b*y
    if d:
        relief = relief + d*(np.exp(-2*t) if basis == "G" else np.maximum(0., 1-t)**2)
    return h + (np.rint(relief*8)/8 if quantize else relief)


def permutations(side):
    a = np.arange(side**2).reshape(side, side)
    return [np.rot90(q, i).ravel() for q in (a, a[:, ::-1]) for i in range(4)]


def index_map():
    # h is the fastest varying dimension, and each family has its own 0,-2,2,-4,4 ordering.
    s = np.array([model(i*len(H) + len(H)//2, ANCHORS, True) for i in range(len(SHAPES))])
    z = (s[:, None, :] + H[None, :, None]).reshape(N, 85)
    need(abs(z) <= 22., "height range")
    lut = ((z + 22)*8).astype(int) + np.arange(85)*len(Z)
    t = np.arange(len(SHAPES))
    planar = [i for i in t if SHAPES[i][2] == 0]
    group = [[0], planar] + [[i for i in t if SHAPES[i][3] in ("-", f)] for f in ("G", "P")]
    need(list(map(len, group)) == [1, 25, 125, 125], "family budget")
    ids = [(np.asarray(s)[:, None]*len(H) + np.arange(len(H))).ravel() for s in group]
    return lut, ids


LUT, IDS = index_map()


def direct(image, width, cid, part):
    """Independent scalar projection and bilinear recomputation for physical winners."""
    xy = ANCHORS[part]*width/2
    z = model(cid, ANCHORS[part], True)
    values = []
    for v in (0, 1):
        x = ORIGIN[v, 0] + (T[v, 0]*z - xy[:, 0])/PITCH
        y = ORIGIN[v, 1] + (xy[:, 1] - T[v, 1]*z)/PITCH
        j, i = np.floor(x).astype(int), np.floor(y).astype(int)
        a, b = x - j, y - i
        k, l = j + (a > 0), i + (b > 0)
        raw = image[v]
        f = ((1-b)*((1-a)*raw[i, j] + a*raw[i, k]) + b*((1-a)*raw[l, j] + a*raw[l, k]))
        need(np.isfinite(f), "direct projection out of support")
        f -= f.mean()
        rms = np.sqrt(f @ f/len(f))
        if rms < .003:
            return None
        values.append(f/rms)
    return float(values[0] @ values[1]/len(f))


class Search:
    def __init__(self, width):
        need(width in WIDTHS, "width")
        self.width = width
        self.coeff = []
        for v in (0, 1):
            uv = project(v, ANCHORS[:, None, :]*(width/2), Z)
            a, b = np.moveaxis(uv - np.floor(uv), -1, 0)
            weights = np.stack(((1-a)*(1-b), a*(1-b), (1-a)*b, a*b), axis=-1)
            self.coeff.append((neighbors(uv), weights))

    def scores(self, images):
        need(images.shape == (2, SIZE, SIZE) and images.dtype == np.float64, "image shape")
        traces = []
        for v, (idx, weights) in enumerate(self.coeff):
            native = images[v].ravel()[idx]
            need(np.isfinite(native), "unrendered read")
            traces.append(np.einsum("ijk,ijk->ij", native, weights).ravel())
        result = np.empty((2, 8, N))
        for j, (sl, side) in enumerate(zip(PARTS, (7, 6))):
            vals, valid = [], np.ones(N, bool)
            for t in traces:
                f = t[LUT[:, sl]]
                f -= f.mean(axis=1, keepdims=True)
                norm = np.sqrt(np.einsum("ij,ij->i", f, f))
                valid &= norm/side >= .003
                vals.append(f/np.where(norm > 0, norm, 1.)[:, None])
            for i, idx in enumerate(permutations(side)):
                c = np.einsum("ij,ji->i", vals[0], vals[1].T[idx])
                result[j, i] = np.where(valid, c, np.nan)
        return result

    def fit(self, images, *, check=True):
        scores = self.scores(images)
        choices = []
        worst = 0.
        for ids in IDS:
            family = []
            for phase in (0, 1):
                train = scores[phase][:, ids]
                ok = np.isfinite(train)
                rank = np.where(ok, train, -np.inf)
                win = np.argmax(rank, axis=1)
                count = int(ok[0].sum())
                need(ok.sum(axis=1) == count, "D4 eligibility")
                dirs = []
                for i, m in enumerate(win):
                    if count == 0:
                        dirs.append((-1, 0, 0, None, None))
                        continue
                    cid = int(ids[m])
                    tc = float(train[i, m])
                    other = scores[1-phase, i, cid]
                    val = float(other) if np.isfinite(other) else None
                    dirs.append((cid, count, int((train[i] == tc).sum()), tc, val))
                    if check and i == 0:
                        for p, observed in ((phase, tc), (1-phase, val)):
                            expected = direct(images, self.width, cid, PARTS[p])
                            need((expected is None) == (observed is None), "eligibility")
                            if observed is not None:
                                worst = max(worst, abs(expected - observed))
                family.append(dirs)
            choices.append(family)
        need(worst < 1e-9, "direct recheck")
        return choices, worst


def score(choice, direction=0):
    return min(r[direction][-1] if r[direction][-1] is not None else -1. for r in choice)
