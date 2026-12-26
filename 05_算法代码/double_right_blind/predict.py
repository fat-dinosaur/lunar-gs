"""Image-only E008 admission predictions. Stdout ends in the independent SHA-256."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

from nominal import GSD, HERE, SHARED
import seals as s

FIELDS = {"lon_E", "lat_N", "pid", "line0", "if_image"}


def strip_stats(image):
    a = image[:, 24:5024].astype(float)
    finite = np.isfinite(a)
    def median_delta(axis):
        diff = np.abs(np.diff(a, axis=axis))
        selected = diff[np.isfinite(diff)]
        return float(np.median(selected)) if selected.size else None
    q = np.percentile(a[finite], [5, 50, 95]).tolist() if finite.any() else [None]*3
    return dict(finite_fraction=float(finite.mean()), p05_p50_p95=q,
                median_abs_row_step=median_delta(0), median_abs_col_step=median_delta(1))


def read_image(path, split, key, seen):
    raw = s.read_bytes(path, 40_000_000)
    file_id = s.sha(raw)
    if split == "dev":
        s.require(file_id == s.IMAGE_SHA, "unexpected development image")
    z = s.unpack(raw, FIELDS, 40_000_000)
    image = z["if_image"]
    top, pids = z["line0"], z["pid"]
    s.require(image.shape == (2, 400, 5064) and image.dtype.kind == "f" and
              not np.isinf(image).any() and pids.shape == (2,) and pids.dtype.kind == "U" and
              top.shape == (2,) and top.dtype.kind in "iu", "unexpected strip schema")
    meta = dict(split=split, key=key, image_sha256=file_id, pids=pids.tolist(),
                strip_ids=[s.identify(a) for a in image], step_m=GSD, line0=top.tolist(),
                lon_E=s.scalar(z["lon_E"]), lat_N=s.scalar(z["lat_N"]),
                strip_stats=[strip_stats(a) for a in image])
    return meta, image, s.binding_valid(meta, split, key, seen)


def predict(split, images, out):
    base, root = s.regular(images), s.regular(out)
    s.separate(base, root)
    s.require(not root.exists(), "prediction package exists")
    code = s.sources()
    paths = s.role_paths(base, split, "image.npz")
    seen = set()
    scenes = [read_image(path, split, key, seen) for key, path in paths.items()]
    sys.path.insert(0, str(HERE.parent))
    try:
        import double_right as model
    finally:
        sys.path.pop(0)
    s.require(model.ROOT == SHARED and tuple(model.METHODS) == s.METHODS and
              model.PIDS == s.PIDS and Path(model.__file__).resolve() ==
              (HERE.parent/"double_right/__init__.py").resolve(), "solver binding changed")
    root.mkdir(parents=True)
    cases = []
    with model.rt.pair(shared=SHARED, solution="grail", timing="pds3", bus="v02") as cams:
        for meta, image, layout in scenes:
            strips = tuple(model.Strip(view, line) for view, line in zip(image, meta["line0"]))
            args = (cams, meta["lon_E"], meta["lat_N"], strips)
            result, maps = model.solve_pair(*args)
            result = model.independent_route(*args, result)
            cases.append(s.store_case(root, meta, result, maps, layout))
    s.require(cams.model.sp.ktotal("ALL") == 0 and s.sources() == code, "unsealed runtime")
    return s.write_new(root/"prediction.json", s.encode(s.header(split, code, cases)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=s.IDS)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(predict(args.split, args.images, args.out))
