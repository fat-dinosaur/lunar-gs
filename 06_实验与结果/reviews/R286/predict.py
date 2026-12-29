"""Predict only from unordered, content-named arrays. No access to a scene API."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from solver import solve, Camera, ARMS, D

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R286"


def packed(value):
    return np.asarray(value, dtype="<f8").tobytes(order="C")


def key(images, calibration):
    return hashlib.sha256(packed(images) + packed(calibration)).hexdigest()


def signature(data):
    h = hashlib.sha256()
    for name in sorted(data):
        h.update(name.encode("ascii"))
        h.update(packed(data[name]))
    return h.hexdigest()


def predict_one(images, calibration):
    camera = Camera(*map(float, calibration))
    data, timing = {}, {}
    for arm in ARMS:
        t = perf_counter()
        sol = solve(images, camera, arm)
        timing[arm] = round(perf_counter() - t, 6)
        assert sol.disparity.shape == (56, 104) and np.isin(sol.disparity, D).all()
        assert np.linalg.eigvalsh(sol.cloud.cov).min() > 0.
        np.testing.assert_allclose(camera.b * camera.f / sol.cloud.xyz[:, :, 0, 2], sol.disparity)
        data[arm] = sol.disparity
        if arm == "witness":
            data.update(eye=sol.support_eye, xyz=sol.cloud.xyz, cov=sol.cloud.cov)
    assert (data["witness"] <= data["none"]).all()
    assert np.array_equal(data["eye"] == 0, data["witness"] == data["none"])
    assert np.array_equal(data["witness"], np.minimum(data["none"], data["free"]))
    return data, timing


def batch(folder):
    if folder not in ("dev", "trial", "fresh"):
        raise ValueError(folder)
    root = CACHE / folder
    if "scene.generator" in sys.modules or "challenge.generator" in sys.modules:
        raise RuntimeError("generator loaded during prediction")
    out = root / "out"
    out.mkdir(exist_ok=True)
    seals, speeds = {}, {}
    for p in sorted((root / "in").glob("*.npz")):
        with np.load(p, allow_pickle=False) as record:
            assert set(record.files) == {"images", "calibration"}
            frames, param = record["images"], record["calibration"]
        assert frames.dtype == np.float64 and param.shape == (4,)
        assert key(frames, param) == p.stem
        frames.setflags(write=False)
        result, speeds[p.stem] = predict_one(frames, param)
        seals[p.stem] = signature(result)
        np.savez(out / p.name, **result)
    assert len(seals) == (8 if folder == "fresh" else 6)
    root_hash = hashlib.sha256(json.dumps(seals, sort_keys=True).encode("ascii")).hexdigest()
    (root / "seal.json").write_text(json.dumps(seals, sort_keys=True, indent=2) + "\n", encoding="ascii")
    (root / "timing.json").write_text(json.dumps(speeds), encoding="ascii")
    print("sealed", len(seals), root_hash)
    for arm in ARMS:
        print(arm, round(np.mean([r[arm] for r in speeds.values()]), 4), "s")
    try:
        from psutil import Process
        print("peak MiB", Process().memory_info().peak_wset / 2**20)
    except (ImportError, AttributeError):
        pass


if __name__ == "__main__":
    batch(sys.argv[1])
