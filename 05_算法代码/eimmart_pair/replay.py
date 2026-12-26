"""Run as a module. Use separate processes for dense, sparse and sparse-reference."""
from hashlib import sha256
import json
import sys
from time import perf_counter

import numpy as np
import psutil

from .bindings import ADDED, METHODS, N, PIDS, SIX, SPACING, UPDATES, orientation
from .synthetic import BIAS, HEIGHT, SEED, cameras, setup, strips


def require(value, label):
    if not value:
        raise AssertionError(label)


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def dense():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    candidate, cams = setup()
    native = strips(cams)
    before = [digest(st.data) for st in native]
    views = candidate.build_views(cams, 0., 0., native)
    checks = candidate.diagnostics.check_projection(views)
    require(all(c["same_domain"] == c["n"] == 27 and c["maximum"] < 1e-7
                for c in checks), "analytic projection")
    start = perf_counter()
    result, maps = candidate.solve_pair(cams, 0., 0., native)
    elapsed = perf_counter()-start
    require(result["status"] == "ok" and tuple(cams) == PIDS, "dense refused")
    q = result["chosen"]
    require(abs(q["height_m"]-HEIGHT) <= .5 and abs(q["bias_px"]-BIAS) <= .2,
            "height or bias sign")
    reference, other = setup(reference=True)
    r, m = reference.solve_pair(other, 0., 0., native)
    require(encode(result) == encode(r), "search or counts differ")
    require(maps.keys() == m.keys(), "map keys")
    for k, v in maps.items():
        w = m[k]
        require((v.shape, v.dtype, v.tobytes()) == (w.shape, w.dtype, w.tobytes()), k)
    require([digest(st.data) for st in native] == before, "input mutation")
    require(all(maps[k].shape == (N, N) for k in METHODS), "height shape")
    fixed = np.isfinite(maps["stereo"]) & maps["gs_valid"]
    six = np.isfinite(maps["stereo"])
    for k in UPDATES:
        six &= maps[k+"_usable"]
    for k in SIX[1:]:
        six &= maps[k+"_inside"]
    ten = six.copy()
    for k in ADDED:
        inside = orientation(maps[k], maps["plane"], maps["slopes"], step=SPACING)
        np.testing.assert_array_equal(inside, maps[k+"_inside"])
        ten &= np.isfinite(maps[k]) & inside
    for name, mask in (("fixed", fixed), ("common6", six), ("common", ten)):
        np.testing.assert_array_equal(mask, maps[name])
    require(ten.any() and result["counts"]["common"] == int(ten.sum()), "empty/changed common")
    require(not np.shares_memory(maps["common6"], maps["common"]), "aliased masks")
    motion = candidate.diagnostics.motion_errors(views, maps)
    require(tuple(motion) == METHODS[1:], "motion missing a method")
    table = {k: [v.shape, v.dtype.str, digest(v)] for k, v in maps.items()}
    return dict(torch=torch.__version__, chosen=q, counts=result["counts"],
                common6=int(six.sum()), equal_arrays=len(table), dense_s=elapsed,
                max_projection_px=max(c["maximum"] for c in checks),
                method_hashes={k: table[k][-1] for k in METHODS},
                search_sha256=sha256(encode(result)).hexdigest(),
                arrays_sha256=sha256(encode(table)).hexdigest())


def sparse(reference):
    require("torch" not in sys.modules, "use a fresh interpreter for the sparse check")
    bounds = [[-11000., 11000.]]
    cams = cameras(reference)
    native = strips(cams)
    before = [digest(st.data) for st in native]
    start = perf_counter()
    if reference:
        from jackson_pair import native_strips
        from jackson_pair.sparse import bind_sparse
        from jackson_pair.synthetic import SYNTHETIC
        SYNTHETIC.check(cams)
        raw = bind_sparse().coarse(cams, 0., 0., native_strips(native), bounds)
    else:
        solver, cams = setup()
        # Known injection is supplied only for the final comparison flag.
        answer = solver.sparse_witness(cams, 0., 0., native, bounds,
                                       dict(height_m=HEIGHT, bias_px=BIAS))
        require(answer["comparison"] == "consistent", "sparse comparison")
        require(answer["support"] == answer["plane_fit"]["n"], "support")
        require(answer["bias_px"] == answer["row_bias_px"], "sparse sign")
        # Undo only the E008 reporting fields to compare the complete coarse result.
        raw = {k: v for k, v in answer.items() if k not in ("bias_px", "comparison", "plane_fit")}
        raw["support"] = answer["plane_fit"]
    require(raw["status"] == "ok", "sparse refused")
    require("torch" not in sys.modules, "sparse loaded torch")
    require([digest(st.data) for st in native] == before, "input mutation")
    return dict(status=raw["status"], support=raw["support"]["n"], height_m=raw["height_m"],
                bias_px=raw["row_bias_px"], raw_sha256=sha256(encode(raw)).hexdigest(),
                sparse_s=perf_counter()-start)


def run(mode):
    if mode == "dense":
        report = dense()
    elif mode in ("sparse", "sparse-reference"):
        report = sparse(mode == "sparse-reference")
    else:
        raise ValueError("expected dense, sparse or sparse-reference")
    report.update(mode=mode, synthetic_seed=SEED, height_m_injected=HEIGHT, bias_px_injected=BIAS,
                  peak_working_set_bytes=psutil.Process().memory_info().peak_wset)
    require(report["peak_working_set_bytes"] <= 800_000_000, "above development budget")
    return report


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
