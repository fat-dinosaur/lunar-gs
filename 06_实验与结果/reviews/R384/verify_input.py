"""Independent R384 input reproduction, no matching, no proposal access."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(cache):
    """A second arithmetic path: full-frame decoder, signed matrix weights, adjacent slices."""
    info = json.loads(Path(__file__).with_name("support.json").read_text("utf8"))
    expected = info["sources"]
    check(cache.name == "MB14", "source")
    src = cache/"Adirondack-perfect"
    dst = cache.with_name("R384")/"inputs.npz"
    check(not any(p.is_symlink() or p.is_junction() for p in (cache, src, dst.parent, dst)),
          "unexpected link")
    raw = {}
    for name, key in [("im0.png", "im0.png"), ("im1.png", "im1.png"),
                      ("calib.geometry.txt", "calib.txt")]:
        p = src/name
        check(p.is_file() and not p.is_symlink(), "unexpected input")
        raw[key] = p.read_bytes()
        check(sha256(raw[key]).hexdigest() == expected[key], "source changed")
    check(len(raw["calib.txt"].splitlines()) == 6, "geometry only")
    data = dst.read_bytes()
    check(sha256(data).hexdigest() == info["inputs"]["sha256"], "package changed")
    with np.load(BytesIO(data), allow_pickle=False) as pack:
        check(sorted(pack.files) == sorted(("gray8", "images", "valid", "rig", "core", "origins")),
              "members")
        check(np.array_equal(pack["core"], [1394, 34, 1906, 418]), "core")
        np.testing.assert_allclose(pack["origins"], [[-210, 768], [-.941, 768]], rtol=0, atol=1e-10)
        np.testing.assert_allclose(pack["rig"], [3312, 432, 4161.221, 4161.221, 1655.077,
                                                216.186, .176252], rtol=0, atol=1e-10)
        image = pack["images"]
        ok = pack["valid"]
        gray = pack["gray8"]
        check(image.dtype == np.float32 and ok.dtype == np.bool_ and gray.dtype == np.uint8,
              "types")
        for i in (0, 1):
            with Image.open(BytesIO(raw[f"im{i}.png"]), formats=("PNG",)) as src_image:
                check(src_image.mode == "RGB" and src_image.size == (2880, 1988), "storage")
                out = np.asarray(src_image)[768:1200].astype(np.int32) @ np.array([299, 587, 114], np.int32)
            band = np.floor_divide(out+500, 1000)
            check(np.array_equal(gray[i], band), "gray")
        # No call to rig78.canvas: at virtual j, right taps are j-1 and j.
        full = np.zeros((2, 432, 3312), np.float32)
        full[0, :, 210:3090] = gray[0].astype(float)/255.
        right = gray[1].astype(np.int64)
        full[1, :, 1:2880] = (right[:, :-1]*941+right[:, 1:]*59)/255000.
        valid = np.zeros(full.shape, bool)
        valid[0, :, 210:3090] = True
        valid[1, :, 1:2880] = True
        check(np.array_equal(valid, ok), "mask")
        check(full.tobytes() == image.tobytes(), "float image")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    verify(args.cache)
    print("PASS: independent RGB-to-gray, two virtual bands, masks, camera and core. No proposal read.")
