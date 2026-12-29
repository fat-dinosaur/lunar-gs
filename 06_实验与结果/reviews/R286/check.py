"""Synthetic invariants, no challenge access required."""
import numpy as np

from solver import Camera, D, field, old, solve


def same_images(d):
    """Three exact orthographic image-coordinate projections of frontal squares.
    Coordinates of the squares are given by their perspective center projections.
    All sheets have constant Z per object, so shifts are exact even off axis.
    """
    y, x = np.indices((56 * 4, 104 * 4), dtype=float)
    x = (x + .5) / 4 - .5 - 52
    y = (y + .5) / 4 - .5 - 28
    views = []
    for s in (0, 1, -1):
        I = .19 + .08 * np.sin(.51 * (x - s * 2.5) + .38 * y)
        for pos in (0, 7):
            local = x - pos - s*d
            block = (abs(local) <= 1.6) & (abs(y) <= 1.6)
            tag = (abs(local) <= .5) & (abs(y) <= .5)
            tile = .24 + .035 * np.floor(local + .5) + .02 * np.floor(y + .5)
            I = np.where(block, np.where(tag, .90, tile), I)
        u = x - s*13.5
        for a, b in ((-12.5, -8.5), (1.75, 8.75), (15.5, 19.5)):
            mask = (u >= a) & (u <= b)
            pattern = .26 + .1 * np.sin(.43 * u + .27 * y)
            I = np.where(mask, pattern, I)
        I = np.where((abs(u + 10.5) <= .5) & (abs(y) <= .5), .88, I)
        views.append(I.reshape(56, 4, 104, 4).mean((1, 3)))
    return np.array(views)


def ambiguity():
    images = same_images(3)
    np.testing.assert_array_equal(images, same_images(10))
    assert np.array_equal(images[:, 28].argmax(1), [52, 62, 49])
    for s, target, i in ((1, 10, 1), (-1, 3, 2)):
        # Unique reciprocal peak at the target among the 25 labels.
        shifts = np.arange(104)
        offsets = 52 + s*D
        forward = abs(np.interp(offsets, shifts, images[i, 28]) - images[0, 28, 52])
        reverse = abs(np.interp(52 + s*(target - D), shifts, images[0, 28])
                      - images[i, 28, 52+s*target])
        for c in (forward, reverse):
            assert D[c.argmin()] == target and np.count_nonzero(c == c.min()) == 1
    initial = old.paths(old.image_costs(images).mean(0), images[0])[28, 52]
    assert D[initial.argmin()] == 3.
    assert initial[D == 3].item() < .071 and initial[D != 3].min() > .07999
    print("same images, seed", D[initial.argmin()], "minimum gap",
          float(initial[D != 3].min() - initial[D == 3].item()))


def geometry():
    rng = np.random.default_rng(286)
    ref = rng.random((56, 104))
    cost = .025 * rng.random((56, 104, 25))
    modes = old.modes_from(old.paths(cost, ref), 2)
    delta = 0.
    for sign in (-1, 1):
        metric = field(modes, cost, Camera(113., .182), ref, sign, "gauss")
        direct = field(modes, cost, Camera(), ref, sign, "analytic")
        delta = max(delta, abs(metric - direct).max())
        assert metric.min() >= 0 and metric.max() <= 1
        # No source pixel on the appropriate side of this query.
        assert np.all(metric[:, 0 if sign == 1 else -1] == 0)
    assert delta < 1.e-12
    fixture = np.stack([ref, np.roll(ref, 6, 1), np.roll(ref, -6, 1)])
    out = solve(fixture, Camera())
    assert (out.disparity[4:52, 18:86] == 6).all()
    assert np.linalg.eigvalsh(out.cloud.cov).min() > 0
    print("full-volume maximum projection difference", delta)


def safe(h, q, lo, hi, tolerance):
    """Safe on every initially good value in [lo, hi]."""
    a, b = max(lo, h - .5), min(hi, h + .5)
    if b < a or abs(q - h) <= tolerance:
        return True
    return a >= (h + q - tolerance) / 2 if q > h else b <= (h + q + tolerance) / 2


def theorem():
    for q in np.arange(3., 8., .125):
        for a in np.arange(3., 8., .125):
            for b in (a, a + .25, a + .75):
                for tol in (0., .02, .25):
                    h = 5.
                    # Convex pieces can only change slope at h, q.
                    support = [a, b, h - .5, h + .5, h, q]
                    direct = all(abs(q-d)-abs(h-d) <= tol for d in support
                                 if a <= d <= b and abs(h-d) <= .5)
                    assert safe(h, q, a, b, tol) == direct
    print("guard condition OK")


if __name__ == "__main__":
    ambiguity()
    geometry()
    theorem()
