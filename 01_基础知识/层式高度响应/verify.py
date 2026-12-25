"""Run the LH01 synthetic suite. Default is read-only. Invoke with python -B."""
import os

for key in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

import channel_probe
import exposure_check
import finite_probe
import optimizer
import profile_check
import ray_check
import shear_check
import source_check


def run():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    ray = ray_check.run()
    result = dict(scope="LH01 synthetic only, post hoc", ray=ray, renderer=source_check.run(),
                  profiles=profile_check.run(), scalar=optimizer.run(),
                  channels=channel_probe.run(ray["flat"]["kappa_mean"]),
                  nonlinear=finite_probe.run(), shear=shear_check.run())
    finite_probe.check(result["nonlinear"])
    result["per_view_exposure"] = exposure_check.compare(result["shear"])
    return result


def compare(got, expected, path=""):
    if isinstance(expected, dict):
        if got.keys() != expected.keys():
            raise ValueError(path)
        for key in expected:
            compare(got[key], expected[key], path+"/"+key)
    elif isinstance(expected, list):
        if len(got) != len(expected):
            raise ValueError(path)
        for i, value in enumerate(expected):
            compare(got[i], value, path+"/"+str(i))
    elif isinstance(expected, float):
        # The original optimizer uses fp32. Allow for CPU reduction differences.
        fp32 = path.startswith(("/nonlinear/", "/shear/", "/per_view_exposure/"))
        tol = 3.e-6 if fp32 else 2.e-10
        np.testing.assert_allclose(got, expected, rtol=1.e-8, atol=tol, err_msg=path)
    elif got != expected:
        raise ValueError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="replace only this synthetic summary")
    args = parser.parse_args()
    path = Path(__file__).with_name("synthetic.json")
    data = run()
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n"
    if args.save:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        compare(json.loads(text), json.loads(path.read_text(encoding="utf-8")))
    print(sys.version.split()[0], "numpy", np.__version__, "torch", torch.__version__,
          "threads", torch.get_num_threads(), torch.get_num_interop_threads())
    print("LH01", "saved" if args.save else "verified", path.name,
          "null_rms_m", data["nonlinear"]["40"]["null_rms_m"]["0.5"])
    for a in ("0.75", "3.0"):
        row = data["shear"][a]["0.5"]
        print(a, "m : layer - normalized", row["gap_plus_m"], row["gap_minus_m"])


if __name__ == "__main__":
    main()
