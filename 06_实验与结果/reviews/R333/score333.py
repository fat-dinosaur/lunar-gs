"""R333 private evaluator. Run once the complete batch of predictions is sealed."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geometry333 import (B, BANDS, CROP, CX, CY, F, FB, FULL, K_FULL, SHAPE, X0, Y0,
                         Scene, bands, evaluate, require)

# E044 A_30 input, E042 original full-frame SGBM, A station reference.
INPUT = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
START = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
REFERENCE = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
LABELS = {
    "reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    "reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
    "terrain278.py": "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fields(path, expected, keys):
    # Validate and parse the exact same bytes. Never deserialize other members.
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "archive digest mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as pack:
        require(all(pack.files.count(k) == 1 for k in keys), "missing or duplicate field")
        return {key: pack[key] for key in keys}


def terrain():
    files = HERE.parent / "R278"
    for name, signature in LABELS.items():
        require(sha(files / name) == signature, "R278 changed")
    spec = importlib.util.spec_from_file_location("r333_terrain", files / "terrain278.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.masks("A")["lower"]


def assemble(pair, prior, reference, tt):
    require(pair["K"].shape == (3, 3) and np.array_equal(pair["K"], K_FULL), "intrinsics")
    require(pair["baseline_m"].shape == () and float(pair["baseline_m"]) == B, "baseline")

    def cut(arr, boolean=False):
        require(arr.shape == FULL and (arr.dtype == bool if boolean else arr.dtype.kind in "fiu"),
                "source shape or type")
        return arr[CROP].astype(bool if boolean else np.float64, copy=True)

    def gray(arr):
        dn = cut(arr)
        require(np.all((dn >= 0) & (dn <= 4095)), "expected 12-bit DN")
        return np.sqrt(dn/4095.)

    return Scene(left=gray(pair["left"]), right=gray(pair["right"]),
                 vl=cut(pair["valid_left"], True), vr=cut(pair["valid_right"], True),
                 q=cut(reference["q"], True), tt=cut(tt, True),
                 z=cut(reference["depth_m"]), d=cut(reference["disparity_px"]),
                 original=cut(prior["disparity_px"]), windows=bands())


def load_scene(root):
    pair = fields(root / "run/inputs/A_30.npz", INPUT,
                  ("left", "right", "valid_left", "valid_right", "K", "baseline_m"))
    prior = fields(root / "run/predictions/A_30.npz", START, ("disparity_px",))
    ref = fields(root / "eval/A.npz", REFERENCE, ("q", "depth_m", "disparity_px"))
    return assemble(pair, prior, ref, terrain())


def parse_methods(tokens):
    paths = {}
    for token in tokens:
        name, eq, path = token.partition("=")
        require(eq and path and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,59}", name),
                "use method=path.npz; method must be a short public ASCII label")
        require(name.lower() != "sgbm" and name not in paths, "reserved or duplicate label")
        paths[name] = Path(path)
    require(paths, "at least one sealed prediction required")
    return paths


def prediction(path, signature):
    data = fields(path, signature, ("z", "alpha", "image"))
    require(all(x.shape == SHAPE and x.dtype.kind in "fiu" and x.dtype.itemsize <= 8
                for x in data.values()), "invalid left render")
    return data


def batch(root, paths, frozen=None):
    """The rank, support and results for one method never depend on another."""
    require(paths, "empty batch")
    digests = {name: sha(path) for name, path in sorted(paths.items())}
    if frozen is not None:
        require(frozen == digests, "prediction list or digest differs from sealed list")
    # Fail closed before opening the reference if any job lacks a runnable output.
    for name, path in paths.items():
        prediction(path, digests[name])
    scene = load_scene(root)
    report = dict(schema="R333.v1", role="T11_A_30_development", prediction_sha256=digests,
                  checked_external_seal=frozen is not None,
                  input_sha256=dict(stereo=INPUT, sgbm=START, reference=REFERENCE, **LABELS),
                  evaluator_sha256={k: sha(HERE / k) for k in ("score333.py", "geometry333.py")},
                  numpy=np.__version__, camera=dict(crop_xy=[X0, Y0], shape_hw=SHAPE, f_px=F,
                                                     principal_local=[CX, CY], B_m=B, fB_px_m=FB),
                  window=dict(x=[800, 1575], y=[[t, t+64] for t in BANDS]),
                  methods={"SGBM": evaluate(scene)})
    for name, path in sorted(paths.items()):
        report["methods"][name] = evaluate(scene, **prediction(path, digests[name]))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--polar", required=True, type=Path, help="T11 root containing run and eval")
    ap.add_argument("--out", required=True, type=Path, help="new private aggregate JSON file")
    ap.add_argument("--hashes", type=Path, help="optional sealed JSON object {method: sha256}")
    ap.add_argument("pred", nargs="+", help="method=path.npz (one or more)")
    args = ap.parse_args(argv)
    require(not args.out.exists(), "refusing to overwrite output")
    frozen = None
    if args.hashes is not None:
        def unique(pairs):
            require(len(dict(pairs)) == len(pairs), "duplicate seal entry")
            return dict(pairs)
        frozen = json.loads(args.hashes.read_text("utf-8-sig"), object_pairs_hook=unique)
        require(isinstance(frozen, dict), "seal object required")
    paths = parse_methods(args.pred)
    result = batch(args.polar, paths, frozen)
    raw = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw)


if __name__ == "__main__":
    main()
