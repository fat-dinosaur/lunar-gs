"""Materialize the restricted E007 image stage. No labels, truth, simulator, or score data."""
import argparse
import csv
from pathlib import Path
import shutil

from storage import ROOT, EX, digest, encoded, load, save, sha

DATA = "04_月球数据/"
ALG = "05_算法代码/"
PROTOCOL = "06_实验与结果/protocols/E007.json"
CODE = {
    DATA+"lalt_images": ["products.json"],
    DATA+"orbit": ["pushbroom.py", "scenes.csv"],
    DATA+"lalt_orbit": ["runtime.py", "acquire.py", "plan.json", "inputs.csv", "track_windows.csv"],
    DATA+"wide_ties": ["wide_match.py", "wide_rays.py"],
    DATA+"wide_transfer": ["wide_coarse.py", "plan.json"],
    DATA+"laser_support": ["laser_support.py", "laser_kernels.py"],
    ALG+"wide_stereo": ["directions.py", "dense.py", "geometry.py", "strips.py", "sweep.py"],
    ALG+"relief_update": ["__init__.py", "relief_update.py"],
    ALG+"relief_inverse": ["__init__.py", "relief_inverse.py"],
    ALG+"external": ["model.py", "sensor.py", "guarded.py", "storage.py", "witness.py",
                     "footprints.py", "support_checks.py", "prediction_stage.py", "predict_track.py"],
}
JOB = ROOT/"local/external/E007/image_run"
LOCK = EX/"protocols/E007_sources.json"


def inventory():
    return [f"{p}/{name}" for p in CODE for name in CODE[p]]+[PROTOCOL]


def source_list(root):
    return {s: digest(root/s) for s in inventory()}


def inputs():
    files = {}
    with (ROOT/DATA/"lalt_orbit/inputs.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["solution"] in ("both", "grail"):
                if r["pool"] not in ("local", "orbit") or Path(r["file"]).name != r["file"]:
                    raise ValueError("kernel list")
                group = "lalt_orbit" if r["pool"] == "local" else "orbit"
                files[f'local/{group}/{r["file"]}'] = r["sha256"]
    for row in load(ROOT/DATA/"lalt_images/products.json"):
        if row["id"] not in ("M1115627847LC", "M1115656261LC"):
            raise ValueError("input image")
        files[f'local/lalt_images/{row["id"]}.IMG'] = row["image_sha256"]
    if len(files) != 19:
        raise ValueError("asset inventory")
    return files


def stage(freeze_digest):
    if digest(LOCK) != freeze_digest:
        raise ValueError("expected source seal")
    frozen = load(LOCK)
    src = source_list(ROOT)
    if src != frozen["prediction"]:
        raise ValueError("prediction source changed")
    gate = EX/"replication/E007_phantoms/test"
    for name in ("paired", "guarded"):
        p = gate/name/"summary.json"
        if not load(p)["proceed"] or digest(p) != frozen["gates"][name]:
            raise ValueError("required artificial preflight failed")
    if JOB.exists():
        raise FileExistsError("use the original staged inputs")
    JOB.mkdir(parents=True)
    # Copies rather than links. The job sees the two original images, kernels and geometry only.
    for local, wanted in {**src, **inputs()}.items():
        p = JOB/local
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/local, p)
        if digest(p) != wanted:
            raise ValueError("staging integrity")
    save(JOB/"job.json", encoded(dict(freeze_sha256=freeze_digest, prediction=src, assets=inputs())))
    print("stage identity", digest(JOB/"job.json"))


def check_stage(key):
    if Path.cwd().resolve() != ROOT or digest(ROOT/"job.json") != key:
        raise ValueError("wrong isolated job or working directory")
    j = load(ROOT/"job.json")
    if j["prediction"] != source_list(ROOT) or j["assets"] != inputs():
        raise ValueError("wrong prediction or inventory")
    permitted = {"job.json", *j["prediction"], *j["assets"]}
    for p in ROOT.rglob("*"):
        if p.is_symlink() or p.is_junction():
            raise ValueError("linked path")
        if p.is_file() and p.relative_to(ROOT).as_posix() not in permitted and not p.is_relative_to(ROOT/"out"):
            raise ValueError("unexpected asset")
    return j


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("digest")
    stage(a.parse_args().digest)
