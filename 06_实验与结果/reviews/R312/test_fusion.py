"""Artificial checks, including boundaries, merged signs, ties and invalid samples."""
import numpy as np
from fusion import belt, combine, connected, energy, layout, need


def components():
    diff = np.zeros((9, 13))
    diff[1, 1], diff[2, 2], diff[3, 3] = -6, 8, 9
    diff[1, 8:10] = (-8, 8)
    diff[7, 3:5] = (-12, 10)
    high = np.abs(diff) > 4
    pick, mix, r = connected(diff, high)
    need(r == dict(components=3, mixed=3, ties=1, largest=3), "component ids")
    need(np.all(mix == high) and pick[1, 1] and pick[1, 8] and not pick[7, 4], "median")
    empty = np.zeros_like(high)
    need(not connected(diff, empty)[0].any(), "empty")


def paths():
    high = np.zeros((3, 18), bool)
    high[0, 0] = high[0, 6] = high[1, 17] = True
    selected = high.copy()
    selected[0, 6] = False
    low = ~high
    low[:, 14] = False
    dist, tied = belt(high, low, selected)
    need(np.all(tied[:, 3]) and not dist[:, 3].any(), "equidistant")
    need(np.array_equal(dist[0, :12], (0, 1, 2, 0, -2, -1, 0, -1, -2, -3, -4, 0)),
         "four steps")
    need(dist[2, 1] == 2 and dist[1, 15] == 2 and dist[1, 13] == 0, "diagonal or barrier")


def values():
    a = np.full((3, 70), 100.)
    b = a.copy()
    b[:, :64] = 96
    b[:, 64:] = 102
    b[0, 0] = 95.9375
    b[1, 1] = 100
    a[2, 12] = b[1, 9] = np.nan
    a[0, 13] = b[0, 13] = np.nan
    data, info = layout(a, b)
    need(info["high"] == 1 and data["delta"][0, 1] == 4 and data["delta"][0, 65] == -2,
         "threshold and tiles")
    need(data["dist"][1, 1] == 1, "diagonal")
    ans = combine(a, b, np.ones_like(a), np.zeros_like(b), data)
    need(ans["BW"][1, 1] == 100 and ans["B"][1, 1] == 98 and ans["T"][1, 1] == 99.6,
         "offset overshoot and taper")
    need(ans["B"][0, 0] == ans["T"][0, 0] == 100, "high never averaged")
    need(ans["T"][2, 12] == 96 and ans["T"][1, 9] == 100 and np.isnan(ans["T"][0, 13]),
         "single or none")
    zero = combine(a, b, np.zeros_like(a), np.zeros_like(b), data)
    need(zero["BE"][0, 62] == 100 and zero["T"][0, 62] == 98, "fallback")


def windows():
    rng = np.random.default_rng(312)
    imgs = rng.random((2, 16, 100), dtype=np.float32)
    valid = np.ones_like(imgs, dtype=bool)
    d = np.full((16, 100), 64.25)
    y = np.array([0, 8, 12])
    e, ok = energy(imgs, valid, d, y)
    l = imgs[0, 4:13, 76:85].astype(float)
    r = .25*imgs[1, 4:13, 11:20].astype(float)+.75*imgs[1, 4:13, 12:21].astype(float)
    need(abs(e[1, 80]-min(l.var(), r.var())) < 1e-14 and ok[1, 80], "window")
    need(not (ok[0].any() or ok[2].any() or ok[1, 68]), "border")
    valid[1, 12, 20] = False
    e, ok = energy(imgs, valid, d, y)
    need(not ok[1, 80] and e[1, 80] == 0, "invalid interpoland")


if __name__ == "__main__":
    components()
    paths()
    values()
    windows()
    print("R312: components, support, paths, tiles, energy and interpolation passed")
