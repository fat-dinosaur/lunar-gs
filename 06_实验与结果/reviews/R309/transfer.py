"""R309. Counterfactual area-integrated layer transfer with immutable proposals."""
import numpy as np
from rival import method

CROP = np.s_[4:52, 18:86]
ARMS = ("main", "point", "open", "texture", "median", "unit", "rival")


def leaders(disparity, sign):
    """Return top two source columns on each projected half of a target pixel."""
    height, width = disparity.shape
    rows, cols = np.indices((height, width))
    slots = (2*(cols + 18) + sign * np.rint(2*disparity).astype(int))[..., None] + np.arange(2)
    # Pack a positive depth bin and an unambiguous tie break. No two different
    # sources at equal disparity overlap on the same half lattice.
    code = (2*disparity).astype(int) * width + cols
    first = np.full((height, 208), -1, dtype=int)
    second = first.copy()
    item = rows[..., None], slots
    np.maximum.at(first, item, code[..., None])
    lower = np.where(first[item] == code[..., None], -1, code[..., None])
    np.maximum.at(second, item, lower)
    return first, second


def reprojection(center, side, labels, sign, point=False):
    """The two observed slot addresses of a proposed unit-width footprint.

    Other surfaces come from the cropped, frozen donor except the query itself.
    Radiance is constant inside each projected unit. Arithmetic averages model
    a box detector, not alpha blending of an opacity stack.
    """
    donor = labels[..., 0]
    top, second = leaders(donor, sign)
    h, w = donor.shape
    y, x = np.indices((h, w))
    y, x = y[..., None, None], x[..., None, None]
    slot = (2*(x+18) + sign*np.rint(2*labels).astype(int)[..., None]) + np.arange(2)
    ref = center[CROP]
    color = ref[..., None, None]

    def without_self(address):
        code = top[y, address]
        code = np.where((code >= 0) & (code % w == x), second[y, address], code)
        return code // w * .5, ref[y, code % w]

    depth, value = without_self(slot)
    closer = depth >= labels[..., None] + 1.
    hit = np.where(closer, value, color)
    rho = closer.mean(-1)
    measured = side[y+4, slot//2]
    if point:
        # Compare center samples without resolving the other half of the pixel.
        obs = measured.mean(-1)
        v = abs(obs - color[..., 0])
        o = abs(obs - hit.mean(-1))
    else:
        # For a fractional shift the two receiving pixels each have a companion
        # half not covered by the proposal. If absent, use a flat extension.
        companion_depth, companion = without_self(slot ^ 1)
        companion = np.where(companion_depth > 0, companion, color)
        aligned = slot[..., :1] % 2 == 0
        plain = np.where(aligned, color, .5*(color + companion))
        obscured = np.where(aligned, hit.mean(-1, keepdims=True), .5*(hit + companion))
        v = np.minimum(abs(measured - plain), .16).mean(-1)
        o = np.minimum(abs(measured - obscured), .16).mean(-1)
    return np.minimum(v, .16), np.minimum(o, .16), rho


def prices(center, side, labels, sign, arm):
    patch = method._match(center, side, labels, sign)
    if arm == "texture":
        return patch, np.full_like(patch, np.inf)
    v, o, rho = reprojection(center, side, labels, sign, point=(arm == "point"))
    # A contradictory foreground raises the price of claiming a clear ray.
    visible = .5*(patch + v) + .5*np.clip(v - o, 0., .08)
    hidden = .018 + o + .08*(1. - rho)
    return visible, hidden


def choose(images, witness, arm="main"):
    """After donor construction, choose only from the original clipped cross."""
    images = np.asarray(images, dtype=float)
    w = np.asarray(witness, dtype=float)
    if (arm not in ARMS or images.shape != (3, 56, 104)
            or not np.all((images >= 0.) & (images <= 1.))
            or w.shape != (56, 104) or not np.all((w >= 2) & (w <= 14))
            or not np.array_equal(2*w, np.rint(2*w))):
        raise ValueError("unknown method, images or donor")
    if arm == "rival":
        return method.choose(images, w)
    labels = method._labels(w)
    here = labels[..., :1]
    if arm in ("median", "unit"):
        # Ignore padded copies of the center at crop borders.
        valid = np.ones(labels.shape, dtype=bool)
        valid[0, :, 1] = valid[-1, :, 2] = False
        valid[:, 0, 3] = valid[:, -1, 4] = False
        dist = abs(labels[..., :, None] - labels[..., None, :])
        term = dist if arm == "median" else (dist > .5)
        energy = (term * valid[..., None, :]).sum(-1)
    else:
        a, ha = prices(images[0], images[1], labels, 1, arm)
        b, hb = prices(images[0], images[2], labels, -1, arm)
        base = .5*np.minimum(a + b, np.minimum(a + hb, ha + b))
        # Charge one R273 step to replace the original estimate, once per site.
        if arm != "open":
            base += .008 * (labels != here)
        energy = method._paths(labels, base, images[0][CROP])
    pick = energy.argmin(-1)
    out = w.copy()
    out[CROP] = np.take_along_axis(labels, pick[..., None], axis=2)[..., 0]
    return out
