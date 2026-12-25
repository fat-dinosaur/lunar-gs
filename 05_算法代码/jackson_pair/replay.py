"""End-to-end artificial-only parity check. No external input paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jackson_pair import METHODS, PIDS, SIX
from jackson_pair.bindings import ADDED
from jackson_pair.synthetic import setup, strips


def signature(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def run():
    solver, cams = setup()
    native = strips(cams)
    before = tuple(signature(im.data) for im in native)
    views = solver.build_views(cams, 0., 0., native)
    checks = solver.diagnostics.check_projection(views)
    if not all(x["same_domain"] == x["n"] == 27 and x["maximum"] < 1.e-7 for x in checks):
        raise AssertionError("analytical geometry failed")
    start = perf_counter()
    six, old = solver.six.solve_pair(cams, 0., 0., native)
    middle = perf_counter()
    print("six", six["status"], "seconds", middle-start, flush=True)
    result, maps = solver.solve_pair(cams, 0., 0., native)
    end = perf_counter()
    print("ten", result["status"], "seconds", end-middle, flush=True)
    if not old or result["status"] != "ok":
        raise AssertionError((six["status"], result["status"]))
    expected = dict(six, counts=dict(six["counts"], common=int(maps["common"].sum())))
    if expected != result:
        raise AssertionError("search, status or existing count changed")
    for key, array in old.items():
        np.testing.assert_array_equal(array, maps["common6" if key == "common" else key])
    mask = old["common"].copy()
    for name in ADDED:
        inside = solver.core.orientation(maps[name], old["plane"], old["slopes"], step=1.5)
        np.testing.assert_array_equal(inside, maps[name+"_inside"])
        mask &= np.isfinite(maps[name]) & inside
    np.testing.assert_array_equal(mask, maps["common"])
    if not mask.any() or np.shares_memory(maps["common"], maps["common6"]):
        raise AssertionError("bad ten-way support")
    q = result["chosen"]
    if abs(q["height_m"]-48.) > .5 or abs(q["bias_px"]-6.) > .2:
        raise AssertionError("wrong height or line sign")
    motion = solver.diagnostics.motion_errors(views, maps)
    if tuple(motion) != METHODS[1:]:
        raise AssertionError("motion diagnostics omitted a method")
    stats = {name: dict(count=int(np.isfinite(maps[name]).sum()),
                        digest=signature(maps[name]), mae_m=float(abs(maps[name][mask]-48.).mean()))
             for name in METHODS}
    sparse = solver.sparse_witness(cams, 0., 0., native, [[-11000., 11000.]], q)
    if sparse["status"] != "ok" or sparse["comparison"] != "consistent":
        raise AssertionError("sparse synthetic check failed")
    print("sparse", sparse["status"], "seconds", perf_counter()-end, flush=True)
    if before != tuple(signature(im.data) for im in native) or result != expected:
        raise AssertionError("witness changed inputs")
    if tuple(cams) != PIDS or tuple(old[k].shape for k in SIX) != ((129, 129),)*6:
        raise AssertionError("wire layout")
    return dict(kind="manufactured constant-radius surface, artificial camera and texture only",
                injected_height_m=48., injected_second_line_px=6., seed=140503,
                versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                              numpy=np.__version__, scipy=scipy.__version__),
                projection=checks, choice=q, competitor_gap=result["competitor_gap"],
                counts=result["counts"], common6=int(maps["common6"].sum()),
                original_maps_equal=len(old), maps=stats,
                sparse={k: sparse[k] for k in ("status", "height_m", "bias_px", "support", "comparison")},
                motion_max_px={k: [v["maximum"] for v in pair] for k, pair in motion.items()})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    body = json.dumps(run(), indent=2, allow_nan=False, sort_keys=True)+"\n"
    path = Path(__file__).resolve().with_name("synthetic_check.json")
    if args.save and not path.exists():
        path.write_text(body, encoding="utf8", newline="")
    if path.read_text(encoding="utf8") != body:
        raise AssertionError("replay differs from synthetic_check.json")
    print("verified", sha256(body.encode()).hexdigest())
