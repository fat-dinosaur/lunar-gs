"""Preparation only. Independent rational section and outline checks for R286."""
from fractions import Fraction as Q
import json

import numpy as np

from storage import CACHE, HERE, check_file, digest, peak, publish, read
from R273.scene import generator as solid
from R286.challenge import generator as sheet


CAM = ((112., .124), (84., .179), (118., .165), (92., .112))
CROP = np.s_[4:52, 18:86]


def inside(label, x, y):
    """Re-express the registered boundaries in exact central coordinates."""
    if label == "all":
        return True
    if label == "washer":
        r = ((4*x+y)/100)**2 + ((y+1)/19)**2
        return 29 <= 100*r <= 100
    if label == "screen":
        t = 100*x + 17*y
        return abs(y) <= 27 and abs(t) <= 2900 and 300 <= t % 1400 <= 1100
    if label == "angle":
        return abs(y) <= 23 and abs(100*x + 800 - 43*abs(y+1)) <= 1800
    if label == "arc":
        return abs(500*x - 295*y + 8*y*y - 4000) <= 2125
    if label == "lozenge":
        return ((100*x+800-31*y)/2000)**2 + ((y+2)/21)**2 <= 1
    if label == "leaf":
        return ((5*x-40+2*y)/100)**2 + ((y-4)/17)**2 <= 1
    if label == "fins":
        t = 500*x - 160*y
        return abs(t) < 16000 and min(t % 6000, -t % 6000) <= 775+23*y
    if label == "wing":
        return ((50*x+350+9*y)/1200)**2 + ((y-1)/21)**2 <= 1
    if label == "rim":
        r = ((x-7)/18)**2 + ((y+1)/15)**2
        return 55 <= 100*r <= 100
    if label == "spar":
        return abs(y) <= 21 and abs(50*x + 31*y + 100) <= 115
    raise ValueError(label)


def section(planes, y):
    for plane in planes:
        p, a, c, k = (Q(str(z)) for z in (plane.p, plane.a, plane.c, plane.k))
        yield p+c*y+k*y*y, a, plane.outline


def check_sheet(i, f, b, truth):
    # At fixed y a sheet maps a central abscissa x to disparity A+a*x.
    # Invert the lateral mapping on each sheet before testing its central aperture.
    fb = Q(str(f)) * Q(str(b))
    disp, vis, edge = truth["disparity"], truth["visible"], truth["edge"]
    exact = np.empty((56, 104), object)
    observed = np.empty_like(vis)
    max_gap = 0.
    for v in range(56):
        y = Q(2*v-55, 2)
        cols = tuple(section(sheet._SCENES[i], y))
        for u in range(104):
            x = Q(2*u-103, 2)
            d = max(c+a*x for c, a, shape in cols if inside(shape, x, y))
            assert d > 0
            exact[v, u] = d
            max_gap = max(max_gap, abs(float(d) - disp[v, u]))
            for j, s in enumerate((1, -1)):
                first = d
                for c, a, shape in cols:
                    alt = (x + s*(d-c)) / (1+s*a)
                    da = c + a*alt
                    if da > first and inside(shape, alt, y):
                        first = da
                observed[j, v, u] = (0 <= u+s*d <= 103 and
                                     (first == d or fb/d - fb/first <= Q(1, 10**8)))
    assert max_gap < 1.e-12, (i, max_gap)
    np.testing.assert_array_equal(observed, vis)
    expected = np.zeros_like(edge)
    for v in range(56):
        for u in range(104):
            for dv, du in ((0, 1), (1, 0)):
                if (v+dv < 56 and u+du < 104 and
                        abs(exact[v, u] - exact[v+dv, u+du]) >= 1):
                    expected[max(0, v-1):v+dv+2, max(0, u-1):u+du+2] = True
    np.testing.assert_array_equal(expected, edge)
    print("exact R286", i, "max disparity residual (px)", max_gap, flush=True)


def examples(suite):
    if suite == "R273":
        check_file("R273/scene/generator.py",
                   "7864953c6e102deca3a59f0cbb8f4b3ee011192081b243d7ea998eaf401ddb87")
        assert (solid.F, solid.B, solid.CX, solid.CY) == (96., .15, 51.5, 27.5)
        hashes = {int(r["scene"]): r["sha256"] for r in read(HERE.parent / "R285/fingerprints.csv")
                  if r["arm"] == "images"}
        phase, n = "trial", 6
    else:
        assert suite == "R286"
        check_file("R286/challenge/generator.py",
                   "9189f476486246e043c9de5b42cc4bdc2461f86c67a31818fe50abb2098fdaa7")
        hashes = {int(r["i"]): r["images_sha256"]
                  for r in read(HERE.parent / "R286/challenge/inputs.csv")}
        phase, n = "fresh", 8
    seals = json.loads((HERE.parent / "R286" / f"{phase}_seal.json").read_text("ascii"))
    assert len(hashes) == len(seals) == n
    for i in range(n):
        if suite == "R273":
            frames, truth = solid.render(i)
            f, b = 96., .15
        else:
            frames, camera, truth = sheet.render(i)
            f, b = CAM[i % 4]
            assert camera == dict(f=f, b=b, cx=51.5, cy=27.5)
        params = np.array([f, b, 51.5, 27.5], float)
        key = digest(frames, params)
        assert digest(frames) == hashes[i]
        d = truth["disparity"]
        assert 2.5 <= d.min() and d.max() <= 13.5
        for s in (-1, 1):
            u = (np.arange(104) + s*d)[CROP]
            assert u.min() >= 0 and u.max() <= 103
        yield i, key, frames, params, truth, seals.pop(key)
    assert not seals


def prepare():
    inbox = CACHE / "in"
    inbox.mkdir(parents=True, exist_ok=True)
    rows = []
    for suite in ("R273", "R286"):
        for i, key, frames, params, truth, _ in examples(suite):
            f, b = params[:2]
            if suite == "R286":
                check_sheet(i, f, b, truth)
            np.savez(inbox / f"{key}.npz", images=frames, calibration=params)
            rows.append(dict(suite=suite, scene=i, f_px=f, b_m=b, image_sha=digest(frames),
                             input_sha=key, truth_sha=digest(truth["disparity"],
                                                            truth["visible"], truth["edge"])))
    assert len(list(inbox.glob("*.npz"))) == len(set(r["input_sha"] for r in rows)) == 14
    publish("inputs.csv", rows)
    peak()


if __name__ == "__main__":
    prepare()
