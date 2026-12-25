"""Run from the review worktree with conda py312, python -B. Stdout only."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

import height
import photometry
from projection import (C, IDS, O, P, REV, Exact, Pair, View, check, sha,
                        source, trajectory, validate)

L = "05_算法代码/src/lunargs/"
SEEN = {"manifest.json": "9171e95619e5e626f1fcca1442f7f212f770f57dd06b8e6beb5ca1358bba52a7",
        "surfaces.npz": "536d25dfd779752385aabba2ba1a3ca8d724c21089f3879d827948cbe2e9de43"}


def sanity():
    # A depth fold spanning an interior vertex, then a hole in that segment.
    row = np.array([[0., 0., 2.]])
    uv = np.array([[0., 1., .5]])
    np.testing.assert_array_equal(photometry.hidden(row, uv, [0], np.arange(3)), [[False, False, False]])
    uv[0, 2] = 0
    np.testing.assert_array_equal(photometry.hidden(row, uv, [0], np.arange(3)), [[True, False, False]])
    row[0, 2] = np.nan
    np.testing.assert_array_equal(photometry.hidden(row, uv, [0], np.arange(3)), [[False, False, False]])
    # A linear ramp, with the ray crossing a grid boundary before the solution.
    y, x = np.indices((64, 64), dtype=float)
    h = x+y-58
    p, d = np.array([30.99, 30]), np.array([.005, -.001])
    np.testing.assert_allclose(height.intersect(h, p, d), 2.99/.996, rtol=1e-12)
    h[30, 32] = np.nan
    check(np.isnan(height.intersect(h, p, d)), "invalid cell")
    # Missing cell cannot bridge nearby samples.
    edges = height.edge_lists([(2, 1), (2, 2), (2, 3), (3, 3)], [True, False, True, True])
    check(len(edges["east"]) == 0 and edges["south"].tolist() == [[2, 3]], "bad adjacency")


def run(local):
    sanity()
    model = json.loads(source(C+"coefficients.json"))
    cfg = json.loads(source(P+"E002.json"))
    pair = Pair(cfg, model)
    check(cfg["anchor"] == model["anchor"] == "LRRR" and model["frame"] == "MOON_ME_DE421"
          and cfg["quality"] == list(range(10, 15)) and cfg["opacity_threshold"] == .5
          and cfg["stereo"] == dict(max_abs_m=12, increment_m=.1, window=5), "wrong settings")
    folder = local/"04_训练输出/E002"
    files = {name: (folder/name).read_bytes() for name in SEEN}
    check({k: sha(v) for k, v in files.items()} == SEEN, "changed E002 snapshot")
    manifest = json.loads(files["manifest.json"])
    check(manifest["revision"] == REV and manifest["id"] == "E002" and not manifest["dirty_inputs"]
          and manifest["rows"] == 132, "unexpected run")
    for k in ("summary.json", "trials.csv"):
        files[k] = (folder/k).read_bytes()
        check(sha(files[k]) == manifest["outputs"][k], k)
    hashes = {}
    for path in (P+"E002.json", C+"camera.py", C+"coefficients.json", C+"validation.json",
                 L+"apollo.py", L+"rectify.py", O+"scenes.csv", O+"kernels.csv",
                 P+"A11_holdout.json", P+"E002_实施.md", C+"README.md"):
        hashes[path] = sha(source(path))
        if path in manifest["inputs"]:
            check(hashes[path] == manifest["inputs"][path], "source drift "+path)
    s = json.loads(files["summary.json"])
    check(not s["independent"] and not cfg["independent"], "validation status")
    geom = pair.diagnose(s["geometry"])
    views = [View(local/"imagery", pair, i, s["geometry"]["sources"][pid]) for i, pid in enumerate(IDS)]
    with np.load(BytesIO(files["surfaces.npz"]), allow_pickle=False) as archive:
        images, opacity = archive["images"], archive["opacity"]
        surfaces = {k: archive[k] for k in ("mean", "median", "mode", "sweep", "zero")}
    check(np.array_equal(surfaces["zero"], np.zeros((64, 64))), "zero control")
    geom["strips"] = {k: dict(halo_bounds=v.window, raw_halo_max_radius_m=v.radius,
                              levels_iof=v.levels, clipped=v.clipped, label_strip_sha256=v.digests,
                              max_image_diff=np.max(abs(images[i]-v.image)))
                      for i, (k, v) in enumerate(zip(IDS, views))}
    sys.path.insert(0, str(local/"pkg/Lib/site-packages"))
    import spiceypy as sp
    check(Path(sp.__file__).resolve().is_relative_to(local/"pkg"), "SPICE package path")
    with trajectory(sp, local/"orbit") as names:
        cams = [Exact(sp, v) for v in views]
        geom["projection"] = validate(pair, cams)
        photo = photometry.audit(pair, views, cams, surfaces, images, opacity, s["stereo"])
    heights = height.audit(pair, cfg, local/"a11", surfaces, files["trials.csv"], s["native"],
                           photo["controls"]["original_rows"]["best_single_plane_m"])
    return dict(revision=REV, e002_sha256={k: sha(v) for k, v in files.items()}, git_sha256=hashes,
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              spiceypy=sp.__version__, cspice=sp.tkvrsn("TOOLKIT")),
                kernels=names, geometry=geom, photometry=photo, heights=heights)


def compare(a, b, key=""):
    if isinstance(b, dict):
        check(a.keys() == b.keys(), key)
        for k in b:
            compare(a[k], b[k], key+"/"+k)
    elif isinstance(b, list):
        check(len(a) == len(b), key)
        for x, y in zip(a, b):
            compare(x, y, key)
    elif isinstance(b, float):
        np.testing.assert_allclose(a, b, atol=1.e-8, rtol=1.e-12, err_msg=key)
    else:
        check(a == b, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(run(args.local.resolve()), default=lambda a: a.tolist(),
                        sort_keys=True, indent=2, allow_nan=False)
    if args.check:
        compare(json.loads(result), json.loads(Path(__file__).with_name("results.json").read_bytes()))
        print("R002 reproducibility check passed")
    else:
        print(result)
