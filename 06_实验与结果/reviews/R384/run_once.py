"""R384 restricted job. Verification does not access solver output as an array or invoke SGBM."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import PIL


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODULE = ROOT/"04_月球数据/通用立体验证"
sys.path.insert(0, str(MODULE.parent))
from 通用立体验证 import rig78 as r
from 通用立体验证 import rig78_support as s
from 通用立体验证.access import pinned, require

SUMMARY = HERE/"support.json"


def dump(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n")


def lock():
    specs = [HERE/name for name in ("PLAN.md", "PROTOCOL.md", "CHECKS.md", "run_once.py", "test_rig.py")]
    specs += [MODULE/name for name in ("__init__.py", "access.py", "geometry.py",
                                       "rig78.py", "rig78_support.py")]
    specs += [ROOT/"05_算法代码"/name for name in
              ("ellipsoid_gs/field.py", "ellipsoid_gs/train_core.py", "ellipsoid_gs/orbit75.py",
               "stereo_gs/render41.py")]
    specs.append(HERE.parent/"R366/manifest.json")
    return {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in specs}


def inputs_id():
    pin = pinned()
    return {n: pin[r.SCENE, n]["saved_sha256"] for n in r.SOURCES}


def write_pack(path, arr):
    with path.open("xb") as f:
        np.savez(f, **arr)
    return dict(sha256=r.file_id(path), arrays=r.fingerprint(arr))


def verify(root, dest, doc):
    """Hash-only validation of the candidate file. Recompute both inputs from two source images."""
    require(doc["locked"] == lock() and doc["sources"] == inputs_id(), "source changed")
    ref = doc["inputs"]
    prepared = r.prepare(root)
    cached = r.certified(dest/"inputs.npz", ref)
    require(r.fingerprint(prepared) == ref["arrays"], "input preprocessing changed")
    require(all(np.array_equal(x, cached[k]) for k, x in prepared.items()), "array mismatch")
    require(r.file_id(dest/"proposals.npz") == doc["proposals"]["sha256"], "proposal package changed")
    require(doc["support"]["centers"] == sum(doc["support"]["ledger"].values()) == r.N, "denominator")
    return True


def settings(cv2):
    return dict(minDisparity=r.MIN_D, numDisparities=r.LEVELS, blockSize=5, P1=200, P2=800,
                disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=100,
                speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM)


def run(root, dest):
    """One-shot marker survives failure. A newly published report also locks out re-execution."""
    require(not SUMMARY.exists(), "published job: use verify only")
    dest.mkdir(exist_ok=False)
    stage = "preflight"
    try:
        import cv2
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        require(cv2.__version__ == "4.13.0" and cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL(),
                "CPU job mismatch")
        doc = dict(study="R384", scene=r.SCENE, locked=lock(), sources=inputs_id())
        inputs = r.prepare(root)
        doc["inputs"] = write_pack(dest/"inputs.npz", inputs)
        require(r.fingerprint(r.certified(dest/"inputs.npz", doc["inputs"])) == doc["inputs"]["arrays"],
                "initial readback")
        require(inputs["valid"][(slice(None),)+r.CORE].all(), "core image support")
        # Fail safely before any attempt if the complete endpoint support does not fit.
        require(r.X0-r.MAX_D >= 6 and r.X0+r.NX-1-r.MIN_D+6 < r.W, "missing query context")
        require((r.W, r.H, r.MIN_D, r.LEVELS, r.AX, r.VW) ==
                (2880, 432, -209, 1376, -210, 3312), "unregistered search")
        params = settings(cv2)
        algo = cv2.StereoSGBM_create(**params)
        left, right = inputs["gray8"]
        require(left.flags.c_contiguous and right.flags.c_contiguous, "band layout")
        dump(dest/"attempt.json", dict(job="R384", params=params, inputs=doc["inputs"]["sha256"],
                                        opencv=cv2.__version__, numpy=np.__version__, pillow=PIL.__version__))
        stage = "single_call"
        wall, cpu = perf_counter(), process_time()
        raw = algo.compute(left, right)
        times = dict(sgbm_seconds=perf_counter()-wall, sgbm_cpu_seconds=process_time()-cpu)
        stage = "persist"
        require(raw.shape == (r.H, r.W) and raw.dtype == np.int16, "SGBM format")
        code = raw[r.NATIVE].copy()
        with (dest/"core16.npy").open("xb") as f:
            np.save(f, code, allow_pickle=False)
        del raw
        stage = "support"
        wall, cpu = perf_counter(), process_time()
        arrays, stats = s.assess(inputs, code)
        times.update(checks_seconds=perf_counter()-wall, checks_cpu_seconds=process_time()-cpu)
        doc["proposals"] = write_pack(dest/"proposals.npz", arrays)
        doc["support"] = stats
        doc["billing"] = dict(sgbm_calls=1, mode="MODE_SGBM", nominal_band=r.W*r.H*r.LEVELS,
                              nominal_core=r.N*r.LEVELS, probes_per_answer=len(s.PROBES),
                              window_points=81, requested_right_samples=stats["answered"]*len(s.PROBES)*81)
        dump(dest/"timing.json", times)
        stage = "readback"
        verify(root, dest, doc)
        dump(dest/"receipt.json", doc)
        print(json.dumps(dict(support=stats, billing=doc["billing"]), indent=2))
    except BaseException as exc:
        dump(dest/"failure.json", dict(stage=stage, error=type(exc).__name__))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run-once", "verify"))
    p.add_argument("MB14", type=Path)
    args = p.parse_args()
    source = args.MB14.resolve(strict=True)
    require(source.name == "MB14" and not args.MB14.is_symlink() and not args.MB14.is_junction(),
            "expected approved MB14 cache")
    dest = source.with_name("R384")
    require(not dest.is_symlink() and not dest.is_junction(), "output link")
    if args.mode == "verify":
        expected = json.loads(SUMMARY.read_text("utf8"))
        require(json.loads((dest/"receipt.json").read_text("utf8")) == expected, "receipt mismatch")
        verify(source, dest, expected)
        print("PASS: pinned source, both input representations, direct equality, sealed proposal hash, ledger. No SGBM.")
    else:
        run(source, dest)
