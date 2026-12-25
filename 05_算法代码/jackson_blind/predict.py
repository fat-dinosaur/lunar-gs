"""E014 JACKSONPK01 预测。仅收 1..5/image.npz，返回 prediction.json 的 SHA-256。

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
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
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
    import jackson_pair as model
    from next_orbit import runtime
    s.require(Path(model.__file__).resolve() == HERE.parent/"jackson_pair/__init__.py"
              and Path(runtime.__file__).resolve() == DATA/"next_orbit/runtime.py",
              "wrong package origin")
    s.require(model.N == s.N and model.SPACING == GSD and
              tuple(model.METHODS) == s.METHODS and tuple(model.PIDS) == s.PIDS
              and tuple(runtime.PIDS) == s.PIDS and runtime.R == 1737400.
              and runtime.FRAME == "MOON_ME_DE421", "wrong model, camera or frame")
    return model


def sparse_bounds(window, layout, meta):
    s.require(window.site == layout.window and str(window.orbit) == layout.window.split("-")[0]
              and abs(window.lon_e_deg-meta["lon_E"]) <= 1.e-9
              and abs(window.lat_n_deg-meta["lat_N"]) <= 1.e-9, "wrong window geometry")
    return [list(z) for z in window.windows_64_m] if window.stable_64 else []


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


def direct_state(cams):
    """Keep only references to the two collections cleared by next_orbit.runtime.pair."""
    s.require(tuple(cams) == s.PIDS and
              (cams.solution, cams.timing, cams.bus, cams.engine) == ("grail", "pds3", "v02", "direct"),
              "wrong camera order or non-primary runtime")
    backend = cams.model.sp
    s.require(len(backend.scan) == len(s.PIDS) and bool(backend.body), "inactive direct camera")
    return backend.scan, backend.body


def predict(split, images, out):
    base, root = s.regular(images), s.regular(out)
    s.separate(base, root)
    s.require(not root.exists(), "prediction package exists")
    s.require(Path.cwd().resolve() == PROJECT, "run from the merged repository root")
    code = s.sources()
    paths = s.role_paths(base, split, "image.npz")
    seen = set()
    scenes = [read_image(path, split, key, seen) for key, path in paths.items()]
    old = sys.path[:]
    sys.path[:0] = [str(DATA), str(HERE.parent)]
    try:
        model = bind_model()
        from next_orbit.support import read_windows
        windows = read_windows()
        checked = []
        for meta, image, layout in scenes:
            window = windows[layout.window]
            bounds = sparse_bounds(window, layout, meta)
            # The box interpolation flag is diagnostic and cannot change the admission population.
            meta["sparse_geometry"] = dict(stable_64=window.stable_64, windows_64_m=bounds,
                                           interpolated=window.interpolated)
            checked.append((meta, image, layout, bounds))
        cases = []
        root.mkdir(parents=True)
        with model.rt.pair() as cams:
            scan, body = direct_state(cams)
            for meta, image, layout, bounds in checked:
                result, maps = run_case(model, cams, meta, image, bounds)
                cases.append(s.store_case(root, meta, result, maps, layout))
        s.require(not cams and not scan and not body, "direct camera state not cleared")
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
