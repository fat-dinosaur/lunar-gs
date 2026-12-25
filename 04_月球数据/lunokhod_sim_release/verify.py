"""E008 synthetic-only release. Never calls a predictor, scorer or network service."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
ROOT = DATA.parent
SEAL = DATA / "lunokhod_sim_seal"
CACHE = ROOT / "local/lunokhod_sim"
SEAL_DIGEST = "e2626e5f768ac83067f81e824254221310a1dfb41ab7c66e57eb13e5691f7966"
ORDER = [1, 2, 3, 4, 5]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return sha256(data).hexdigest()


def commitments():
    release = json.loads(text_bytes(HERE / "release.json"))
    for name in ("cases.json", "quality.json", "seed.hex", "verify.py"):
        require(sha(text_bytes(HERE / name)) == release["sha256_lf"][name], name)
    manifest = text_bytes(SEAL / "manifest.json")
    require(sha(manifest) == SEAL_DIGEST, "wrong first-stage manifest")
    seal = json.loads(manifest)
    sources = text_bytes(SEAL / "sources.json")
    require(sha(sources) == seal["sources_sha256"], "source list changed")
    for item in json.loads(sources)["files"]:
        require(sha(text_bytes(ROOT / item["path"])) == item["sha256"], item["path"])
    sys.path.insert(0, str(DATA))
    from lunokhod_sim import recipes

    plan = text_bytes(DATA / "lunokhod_sim/plan.json")
    require(sha(plan) == seal["protocol_sha256"], "protocol changed")
    cfg = json.loads(plan)
    token = bytes.fromhex((HERE / "seed.hex").read_text(encoding="ascii"))
    require(sha(token) == cfg["seed_sha256"] == seal["prior_seed_sha256"], "master seed")
    cases = recipes.draw(token, cfg["development"])
    require(sha(canonical(cases)) == cfg["sealed_sha256"] == seal["prior_parameters_sha256"],
            "ordered parameters")
    require(canonical(cases) == canonical(json.loads(text_bytes(HERE / "cases.json"))), "cases.json")
    quality = json.loads(text_bytes(HERE / "quality.json"))
    require(seal["order"] == ORDER and cfg["held_count"] == len(ORDER), "order")
    sites = recipes.candidates()
    checks = cfg["checks"]
    for i, case, row, qc in zip(ORDER, cases, seal["cases"], quality, strict=True):
        require(i == row["order"] and row["image_path"] == f"images/{i}/image.npz", "case order")
        require(sha(token + canonical([i, case["seed"]])) == row["seed_sha256"], f"seed {i}")
        require(sha(canonical(case)) == row["parameters_sha256"], f"parameters {i}")
        require(row["sources_sha256"] == sha(sources), f"sources {i}")
        for key in ("truth_sha256", "image_sha256"):
            require(qc[key] == row[key], f"case {i}, {key}")
        require(len(qc["cameras"]) == len(qc["line0"]) == 2, f"camera pair {i}")
        margin = qc["min_truth_margin_px"]
        require(math.isfinite(margin) and margin > checks["min_truth_margin_px"], f"support {i}")
        for sensor in qc["cameras"]:
            require(0 <= sensor["max_surface_m"] <= checks["radial_max_m"], f"surface {i}")
            require(0 <= sensor["max_roundtrip_px"] <= checks["ray_roundtrip_max_px"], f"ray {i}")
            lo, mean, hi = sensor["min_mean_max_IF"]
            require(math.isfinite(lo) and lo <= mean <= hi and math.isfinite(hi), f"range {i}")
    return token, cases, sites, cfg, quality


def inspect_arrays(cases, sites, cfg, quality):
    import numpy as np

    lo, hi = cfg["images"]["detector_span"]
    n = cfg["truth"]["n"]
    for i, case, qc in zip(ORDER, cases, quality, strict=True):
        d = CACHE / "test" / str(i)
        site = sites[case["site"]]
        require(canonical(json.loads((d / "checks.json").read_bytes())) == canonical(qc), f"report {i}")
        for kind in ("image", "truth"):
            path = d / f"{kind}.npz"
            require(sha(path.read_bytes()) == qc[f"{kind}_sha256"], f"identity {path}")
            with np.load(path, allow_pickle=False) as f:
                for key, coord in (("lon_E", "lon"), ("lat_N", "lat")):
                    val = f[key]
                    require(val.shape == () and val.dtype == np.float64 and val == site[coord], key)
                if kind == "image":
                    require(set(f.files) == {"if_image", "pid", "line0", "lon_E", "lat_N"}, "image fields")
                    a = f["if_image"]
                    require(list(a.shape) == cfg["images"]["shape"] and a.dtype == np.float32, "image")
                    require(f["pid"].tolist() == cfg["camera"], "camera order")
                    require(f["line0"].dtype == np.int32 and f["line0"].tolist() == qc["line0"], "line0")
                    require(np.isfinite(a[:, :, lo:hi]).all() and np.isnan(a[:, :, :lo]).all()
                            and np.isnan(a[:, :, hi:]).all(), "science mask")
                    for layer, sensor in zip(a, qc["cameras"], strict=True):
                        stats = [float(op(layer[:, lo:hi])) for op in (np.min, np.mean, np.max)]
                        require(stats == sensor["min_mean_max_IF"], "radiance summary")
                else:
                    require(set(f.files) == {"height_m", "row_bias_px", "spacing_m", "lon_E", "lat_N"},
                            "truth fields")
                    z = f["height_m"]
                    require(z.shape == (n, n) and z.dtype == np.float64 and np.isfinite(z).all(), "truth")
                    require(z[n//2, n//2] == case["base_m"], "central height")
                    for key, ref in (("row_bias_px", case["bias_px"]), ("spacing_m", cfg["truth"]["spacing_m"])):
                        val = f[key]
                        require(val.shape == () and val.dtype == np.float64 and val == ref, key)


def handoff(quality):
    for folder, stem in (("images", "image"), ("truth", "truth")):
        base = CACHE / folder
        paths = [str(i) for i in ORDER] + [f"{i}/{stem}.npz" for i in ORDER]
        require(sorted(f.relative_to(base).as_posix() for f in base.rglob("*")) == sorted(paths), folder)
        for i, qc in zip(ORDER, quality, strict=True):
            path = base / str(i) / f"{stem}.npz"
            require(sha(path.read_bytes()) == qc[f"{stem}_sha256"], f"handoff {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", action="store_true", help="prepare public.seed for the frozen renderer")
    ap.add_argument("--arrays", action="store_true", help="require original synthetic NPZ and diagnostics")
    ap.add_argument("--handoff", action="store_true", help="also check the two separate delivery directories")
    args = ap.parse_args()
    token, cases, sites, cfg, quality = commitments()
    print("OK: first-stage seal, sources, seed, ordered parameters and five quality reports")
    if args.decode:
        path = CACHE / "public.seed"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as f:
                f.write(token)
        require(path.read_bytes() == token, "existing seed differs")
        print("OK: local/lunokhod_sim/public.seed")
    if args.arrays:
        inspect_arrays(cases, sites, cfg, quality)
        print("OK: 10 synthetic NPZ, metadata, science masks, diagnostics")
    if args.handoff:
        handoff(quality)
        print("OK: separate image and truth handoffs")


if __name__ == "__main__":
    main()
