"""Unordered anonymous inputs. Each frozen estimator receives only one case."""
import sys
from time import perf_counter

import numpy as np

from storage import ARMS, AUX, BASE, CACHE, NEW, SIDE, check_file, digest, peak, publish, signature
from R273 import upstream
from R285 import stereo
from R286 import solver


def frozen():
    check_file("R273/upstream.py",
               "248cb1c6c5a7c46f071d99633e21c35eb49a962ba9f0486adf6f7bf36ffb3b55")
    check_file("R285/stereo.py",
               "c2ddae887bb41fbe01f36bbdf0a78f125bf617d0f7d4be6b048a1d28e6a1b06d")
    check_file("R286/solver.py",
               "911a01322b1f11bae1bfa2c0c58352b790609299bc0ff739da0b0b23b3b9f9ac")
    assert upstream.ARMS == BASE and stereo.ARMS == SIDE
    assert solver.ARMS == ("none", "box2", "gauss2") + NEW
    np.testing.assert_array_equal(upstream.D, np.arange(2, 14.5, .5))


def anonymous():
    assert not {"scenes", "score", "audit"} & sys.modules.keys()
    assert not any(k.startswith(("R273.scene", "R286.challenge")) for k in sys.modules)


def single(images, p):
    assert p.dtype == images.dtype == np.float64 and p.shape == (4,)
    assert images.shape == (3, 56, 104) and 0 <= images.min() < images.max() <= 1
    cam = solver.Camera(*map(float, p))
    data, times = {}, {}
    for name in ARMS:
        start = perf_counter()
        if name in SIDE:
            d = stereo.predict(images, name)
        elif name in ("tent2", "gauss1"):
            d = upstream.reconstruct(images, upstream.Camera(*map(float, p)), name)["disparity"]
        else:
            result = solver.solve(images, cam, name)
            d = result.disparity
            if name == "witness":
                data.update(eye=result.support_eye, xyz=result.cloud.xyz, cov=result.cloud.cov)
        times[name] = perf_counter() - start
        assert d.shape == (56, 104) and np.isin(d, upstream.D).all()
        data[name] = d
    # The checks only inspect finished outputs. They cannot alter predictions.
    x, y, z = np.moveaxis(data["xyz"][:, :, 0], -1, 0)
    v, u = np.indices(z.shape)
    np.testing.assert_allclose(cam.f*cam.b/z, data["witness"], rtol=0, atol=1.e-12)
    np.testing.assert_allclose(cam.cy + cam.f*y/z, v, rtol=0, atol=1.e-12)
    for s in (1, -1):
        np.testing.assert_allclose(cam.cx + cam.f*(x+s*cam.b)/z, u+s*data["witness"],
                                   rtol=0, atol=1.e-12)
    assert (np.linalg.eigvalsh(data["cov"]) > 0).all()
    assert np.array_equal(data["eye"] == 0, data["witness"] == data["none"])
    assert np.array_equal(data["witness"], np.minimum(data["free"], data["none"]))
    keep = (np.abs(data["left"]-data["none"]) <= .5) & (np.abs(data["right"]-data["none"]) <= .5)
    assert np.array_equal(data["guard"], np.where(keep, data["none"], data["reverse"]))
    return data, times


def batch():
    frozen()
    out = CACHE / "out"
    out.mkdir(exist_ok=True)
    files = sorted((CACHE / "in").glob("*.npz"))
    assert len(files) == 14
    seals, times = [], []
    for path in files:
        anonymous()
        with np.load(path, allow_pickle=False) as pack:
            assert sorted(pack.files) == ["calibration", "images"]
            a, p = pack["images"], pack["calibration"]
        assert digest(a, p) == path.stem
        a.setflags(write=False)
        p.setflags(write=False)
        data, timing = single(a, p)
        anonymous()
        assert digest(a, p) == path.stem and set(data) == set(ARMS + AUX)
        np.savez(out / path.name, **data)
        seals.append(dict(input_sha=path.stem, output_sha=signature(data, ARMS + AUX),
                          reverse_sha=digest(data["reverse"]), witness_sha=digest(data["witness"])))
        times.append(timing)
        print("sealed", len(seals), flush=True)
    publish("seals.csv", seals)
    seconds = np.array([[t[a] for a in ARMS] for t in times])
    np.savetxt(CACHE / "seconds.csv", seconds, delimiter=",", header=",".join(ARMS), comments="")
    for arm, t in zip(ARMS, seconds.mean(0), strict=True):
        print(arm, f"{t:.4f} s")
    peak()


if __name__ == "__main__":
    batch()
