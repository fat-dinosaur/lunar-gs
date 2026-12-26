"""E020 EIMMARTA 预测。仅收 1..5/image.npz，返回 prediction.json 的 SHA-256。

在合并后的仓库根执行 predict.py test --images IMG_ROOT --out NEW_PACKAGE。
先由独立保管人封存打印的摘要，核验命令是
seals.py test --predictions NEW_PACKAGE --commitment DIGEST_FILE。
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[_var] = "1"

import numpy as np

if __package__:
    from .nominal import GSD, HERE, DATA, PROJECT
    from . import seals as s
else:
    from nominal import GSD, HERE, DATA, PROJECT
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
    z = s.unpack(raw, FIELDS, 40_000_000)
    image = z["if_image"]
    top, pids = z["line0"], z["pid"]
    s.require(image.shape == (2, 400, 5064) and image.dtype == np.float32 and
              np.isfinite(image[:, :, 24:5024]).all() and pids.shape == (2,) and pids.dtype.kind == "U" and
              top.shape == (2,) and top.dtype == np.int32 and
              np.isnan(image[:, :, :24]).all() and np.isnan(image[:, :, 5024:]).all() and
              z["lon_E"].dtype == z["lat_N"].dtype == np.float64, "unexpected strip schema")
    meta = dict(split=split, key=key, image_sha256=file_id, pids=pids.tolist(),
                strip_ids=[s.identify(a) for a in image], step_m=GSD, line0=top.tolist(),
                lon_E=s.scalar(z["lon_E"]), lat_N=s.scalar(z["lat_N"]),
                strip_stats=[strip_stats(a) for a in image])
    return meta, image, s.binding_valid(meta, split, key, seen)


def bind_model():
    import eimmart_pair as model
    from eimmart_orbit import runtime
    import spiceypy as spice
    s.require(Path(model.__file__).resolve() == HERE.parent/"eimmart_pair/__init__.py"
              and Path(runtime.__file__).resolve() == DATA/"eimmart_orbit/runtime.py"
              and spice.__version__ == "8.4.0" and spice.ktotal("ALL") == 0,
              "wrong package origin")
    s.require(model.N == s.N and model.SPACING == GSD and
              tuple(model.METHODS) == s.METHODS and tuple(model.PIDS) == s.PIDS
              and tuple(runtime.PIDS) == s.PIDS and runtime.R == 1737400.
              and runtime.FRAME == "MOON_ME_DE421" and model.rt is runtime,
              "wrong model, camera or frame")
    return model


def sparse_bounds(eligible, layout, meta):
    """Use exactly the approved center interval, and only for the auxiliary estimate."""
    s.require(layout.window in eligible, "unqualified station")
    bounds = eligible[layout.window]
    meta["sparse_geometry"] = dict(stable_64=True, windows_64_m=bounds, interpolated="checked")
    return [list(pair) for pair in bounds]


def run_case(model, cams, meta, image, bounds):
    strips = tuple(model.Strip(a, top) for a, top in zip(image, meta["line0"], strict=True))
    args = cams, meta["lon_E"], meta["lat_N"], strips
    result, maps = model.solve_pair(*args)
    original = s.encode(result)
    # Geometry intervals are used exclusively by the diagnostic sparse witness.
    annotated = model.independent_route(*args, result, bounds=bounds)
    s.require("sparse" in annotated and
              s.encode({k: v for k, v in annotated.items() if k != "sparse"}) == original,
              "independent route changed dense result")
    return annotated, maps


def camera_state(cams):
    """Keep the CSPICE pool reference for the post-context check. Never clear a foreign pool."""
    s.require(tuple(cams) == s.PIDS and
              (cams.solution, cams.timing, cams.bus, cams.head, cams.engine) ==
              ("grail", "pds3", "v02", "v07", "cspice"),
              "wrong camera order or non-primary runtime")
    for pid, camera in cams.items():
        s.require((camera.pid, camera.pitch, camera.bore, camera.f, camera.k,
                   camera.ns, camera.nl, camera.span) ==
                  (pid, -.007, 2496., 701.57, 1.83e-5, 5064, 52224, (24, 5024)),
                  "wrong native EIMMARTA right camera")
    backend = cams.model.sp
    s.require(backend.ktotal("ALL") == 12 and tuple(cams.model.SCENES) == s.PIDS
              and set(cams.coverage) == set(s.PIDS), "inactive CSPICE camera")
    return backend


def predict(split, images, out):
    base, root = s.regular(images), s.regular(out)
    s.separate(base, root)
    s.require(not root.exists(), "prediction package exists")
    s.require(Path.cwd().resolve() == PROJECT, "run from the merged repository root")
    code = s.sources()
    eligible = s.windows()
    paths = s.role_paths(base, split, "image.npz")
    seen = set()
    checked = []
    for key, path in paths.items():
        meta, image, layout = read_image(path, split, key, seen)
        del image
        checked.append((meta, path, layout, sparse_bounds(eligible, layout, meta)))
    old = sys.path[:]
    sys.path[:0] = [str(DATA), str(HERE.parent)]
    try:
        model = bind_model()
        cases = []
        root.mkdir(parents=True)
        with model.rt.pair() as cams:
            backend = camera_state(cams)
            for meta, path, layout, bounds in checked:
                # Preserve a full-batch preflight without retaining all five camera pairs.
                current, image, _ = read_image(path, split, meta["key"], set())
                s.require(current["image_sha256"] == meta["image_sha256"],
                          "image changed after preflight")
                result, maps = run_case(model, cams, meta, image, bounds)
                cases.append(s.store_case(root, meta, result, maps, layout))
                del image, result, maps
        s.require(not cams and not cams.model.SCENES and backend.ktotal("ALL") == 0,
                  "CSPICE camera state not cleared")
    finally:
        sys.path[:] = old
    s.require(s.sources() == code, "source changed during inference")
    return s.write_new(root/"prediction.json", s.encode(s.header(split, code, cases)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("split", choices=s.IDS)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(predict(args.split, args.images, args.out))
