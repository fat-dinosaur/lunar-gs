"""One-thread synthetic checks for the R018 shift sensitivity operator."""
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from beam_group import Grid, BeamPlan
from beam_shift import ShiftTable, frame_offsets, hierarchical_weights

SEED = 831907
PLAN_SHA = "f2ee90909ba11225caa34bfc426914a242dc3906da669b5db826302ceed3be73"


def require(condition, msg):
    if not condition:
        raise AssertionError(msg)


def digest(file):
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def counterexamples():
    x, y = np.meshgrid([-1., 1.], [-1., 1.])
    p = np.stack([[3.+x, 2.+x], [3.+x, 3.+0*x], [3.-x, 3.+0*x],
                  [3.+x, 3.+0*x], [3.-x, 3.+0*x]])
    t = ShiftTable([-1., 1.], p, [0.]*5, [.2]*5, [0]*5, [0, 1, 1, 2, 3], radius_m=1.)
    levels = {}
    for mode, span in [("track", 0.), ("frame", .4), ("edge", .8)]:
        o = t.compare(mode=mode)
        require(t.audit(o), "audit")
        require(np.max(abs(o["outer_m"]-[.2-span, .2+span])) <= 1.e-8, "nested levels")
        levels[mode] = o["outer_m"]
    v = ShiftTable([-1., 1.], np.array([[3.+0*x, x-.213]]), [0.], [1.], [0], [0], radius_m=1.)
    truncated, cut = [v.compare(max_splits=b, tolerance_m=1.e-6) for b in [0, 32]]
    require(v.audit(cut) and v.audit(truncated), "kink audit")
    require(not truncated["converged"] and cut["converged"], "termination")
    return dict(levels_m=levels, first_edge_methodwise_wrong_m=[-1., 3.],
                first_edge_shared_m=[1., 1.], no_splits=truncated, kink_certificate=cut)


def many_frames():
    """240 fictional frames, 3 endpoints and all three same-frame edges each."""
    rng = np.random.default_rng(SEED)
    axis = np.linspace(-12., 12., 9)
    e, s = np.meshgrid(axis, axis)
    shape = (240, 3, 3, 1, 1)
    reference = rng.normal(size=(240, 1, 3, 1, 1))
    slope = rng.normal(0., .012, shape)
    south = rng.normal(0., .016, shape)
    phase = rng.uniform(-np.pi, np.pi, shape)
    height = (reference+rng.normal(0., .22, shape)+slope*e+south*s
              +.14*np.sin(.22*e-.17*s+phase))
    i, j = [0, 0, 1], [1, 2, 2]
    pred = (height[:, :, j]-height[:, :, i]).transpose(0, 2, 1, 3, 4).reshape(720, 3, 9, 9)
    ref = (reference[:, :, j]-reference[:, :, i]).reshape(-1)
    f = np.repeat(np.arange(240), 3)
    track = f//30
    weight = hierarchical_weights(track, f//3, f, np.tile([0, 3, 3], 240))
    return ShiftTable(axis, pred, ref, weight, track, f, radius_m=12.)


def score_check():
    t = many_frames()
    cases, elapsed = {}, {}
    for mode in ["edge", "frame", "track"]:
        start = perf_counter()
        o = t.compare(mode=mode, tolerance_m=1.e-5, max_splits=512)
        elapsed[mode] = perf_counter()-start
        require(t.audit(o), "partition replay")
        cases[mode] = {k: o[k] for k in ("outer_m", "witness_m", "gap_m", "splits", "converged")}
        cases[mode]["groups"] = len(o["groups"])
        if mode == "track":
            cases[mode]["track_shifts_es_m"] = [v["shifts_es_m"] for v in o["groups"]]
            cases[mode]["same_pose_mae_m"] = o["mae_m"]
    for loose, tight in [("edge", "frame"), ("frame", "track")]:
        a, b = cases[loose]["outer_m"], cases[tight]["witness_m"]
        require(a[0] <= b[0]+1.e-8 and a[1] >= b[1]-1.e-8, "inconsistent relaxation")
    other = t.compare(0, 2, mode="track", tolerance_m=1.e-5, max_splits=512)
    require(t.audit(other), "third method")
    cases["other_candidate_track_m"] = other["outer_m"]
    cases["nominal_mae_m"] = t.mae(np.zeros((t.e, 2)))
    return cases, elapsed


def source_check():
    g = Grid(97, 0., 0., 1.5)
    e, s = g.es()
    h = np.stack((.043*e-.015*s+.14*np.cos(.22*e+.17*s),
                  .039*e-.021*s+.21*np.sin(.19*e-.24*s)))
    valid = np.ones_like(e, bool)
    centers = [[.73, -.4], [38.712, 6.188], [-24.31, -18.8]]
    diameters = [4., 6., 7.12]
    ij = [[0, 1], [0, 2], [1, 2]]
    ref = np.array([1.5, -.6, -2.1])
    direct = BeamPlan(g, centers, diameters, pairs=ij, translation_m=9.)
    rng = np.random.default_rng(SEED)
    angles = rng.uniform(-np.pi, np.pi, 64)
    shifts = np.column_stack((np.cos(angles), np.sin(angles)))
    shifts *= np.r_[np.full(32, 6.), 6.*np.sqrt(rng.random(32))][:, None]

    def at(t):
        return np.stack([direct.pose(z, valid, shift_es_m=t)["delta_m"] for z in h], axis=1)

    poses = np.stack([at(t) for t in shifts])
    rows = []
    for count in (5, 9, 17):
        axis = np.linspace(-6., 6., count)
        f = frame_offsets(g, h, valid, centers, diameters, ij, axis)
        t = ShiftTable(axis, f["pred_m"], ref, np.ones(3)/3., [0]*3, [0]*3,
                       radius_m=6., error_m=f["error_m"], valid=f["valid"])
        o = t.compare(tolerance_m=1.e-6)
        require(o["ok"] and t.audit(o), "invalid synthetic source")
        approx = np.stack([t._values(np.tile(es, (3, 1)))+ref[:, None] for es in shifts])
        require((abs(approx-poses) <= f["error_m"]+1.e-8).all(), "kernel interpolation error")
        losses = abs(poses-ref[None, :, None]).mean(axis=1)
        score = losses[:, 0]-losses[:, 1]
        d = np.stack([at(x[0]) for x in o["shifts_es_m"]])
        reached = abs(d-ref[None, :, None]).mean(axis=1)
        reached = reached[:, 0]-reached[:, 1]
        samples = np.r_[score, reached]
        lo, hi = o["source_outer_m"]
        require(lo-1.e-8 <= samples.min() and hi+1.e-8 >= samples.max(), "source envelope")
        node_error = np.max(abs(at([0., 0.])-f["pred_m"][:, :, count//2, count//2]))
        require(node_error < 1.e-8, "disk moments disagree with E007")
        rows.append(dict(axis_step_m=axis[1]-axis[0], outer_m=o["outer_m"],
                         table_gap_m=o["gap_m"], source_error_m=o["source_error_m"],
                         source_outer_m=o["source_outer_m"], node_max_error_m=node_error,
                         max_edge_interpolation_observed_m=abs(approx-poses).max(),
                         direct_score_at_witness_m=reached,
                         achieved_m=[samples.min(), samples.max()]))
    return rows


def main():
    from threadpoolctl import threadpool_info
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    require(digest(HERE/"PLAN.md") == PLAN_SHA, "plan changed")
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    require(pools and all(t == 1 for _, t in pools), "require one CPU thread")
    cases, elapsed = score_check()
    files = [HERE/"PLAN.md"]
    for directory in ("laser_support", "beam_group", "beam_shift"):
        files.extend(p for p in (HERE.parent/directory).glob("*.py")
                     if directory == "beam_shift" or not p.name.startswith(("test_", "verify")))
    hashes = {p.relative_to(HERE.parent).as_posix(): digest(p) for p in sorted(files)}
    result = dict(synthetic_only=True, seed=SEED, counterexamples=counterexamples(),
                  many_frames=cases, source=source_check(), sha256_lf=hashes,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__,
                               scipy=scipy.__version__, pools=pools, seconds=elapsed))
    payload = json.dumps(result, indent=2, allow_nan=False, default=lambda a: a.tolist())+"\n"
    if args.save:
        (HERE/"synthetic.json").write_text(payload, encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
