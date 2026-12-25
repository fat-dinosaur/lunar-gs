"""R044 numerical audit. Runs without invoking the study writer or external data."""
from collections import defaultdict
from itertools import product
import sys
import numpy as np

from reference import EPS, PHASES, Scene, quadrature, signal, full_entropy
from tables import ALG, HS, SRC, load

sys.path.insert(0, str(SRC))
from camera import Camera
from moment import Stencil

EXTREMA = {}
VALS = defaultdict(list)


def note(k, values, where, low=False):
    value = float(np.min(values) if low else np.max(np.abs(values)))
    assert np.isfinite(value)
    if k not in EXTREMA or (value < EXTREMA[k][0] if low else value > EXTREMA[k][0]):
        EXTREMA[k] = value, where


def check_ray(P, dP, cp, q, h, field, case):
    # Compare the public implementation to the independent complex solve
    # and check the original weights against independently built constraints.
    idx, wr, dwr, f, df = full_entropy(cp, q, h)
    kernel = Stencil(P, dP, q, h).fit()
    assert all(np.array_equal(i, j) for i, j in zip(kernel.index, idx, strict=True))
    w, dw = kernel.w, kernel.dw
    note("max_abs_weight_delta", w - wr, case)
    note("max_abs_h_dweight_delta", h * (dw - dwr), case)
    note("min_weight", w, case, low=True)
    note("max_condition", kernel.condition, case)
    if case[-1] == 4:
        note("max_center_condition", kernel.condition, case)
    note("min_active", len(w), case, low=True)
    note("max_active", len(w), case)
    note("min_effective", 1. / (w @ w), case, low=True)
    note("max_h_l1_dweight", h * np.linalg.norm(dw, 1), case)
    note("max_partition", w.sum() - 1, case)
    note("max_h_dpartition", h * dw.sum(), case)
    note("max_moment_residual", w @ f, case)
    note("max_h_linear_residual", h * (dw @ f + w @ df), case)
    fc = f - w @ f
    eigen = np.linalg.eigvalsh((fc.T * w) @ fc)
    note("min_cov_eigen", eigen, case, low=True)
    note("max_cov_condition_delta", eigen[-1] / eigen[0] - kernel.condition, case)
    a = field[idx]
    note("max_single_value_delta", (wr - w) @ a, case)
    note("max_single_response_delta", (dwr - dw) @ a, case)
    return np.array([wr @ a, dwr @ a])


def compare(rows, s, angle, v, h):
    scene = Scene(s, angle, v)
    q0, _ = scene.project(PHASES * h, 0.)
    axis = h * np.arange(-18, 19)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    field = signal(grid)
    independent = scene.project(grid, 1j * EPS)
    P, dP, J, dJ = Camera(s, angle, v).project(grid)
    for k, lhs, rhs in zip(("P", "dP", "J", "dJ"), (P, dP, J, dJ),
                           (independent[0].real, independent[0].imag / EPS,
                            independent[1].real, independent[1].imag / EPS), strict=True):
        note("max_" + k + "_delta", lhs - rhs, (s, angle, v, h))
    offset, weight = quadrature(h, 3)
    nodes = q0[:, None, :] + offset
    exact = scene.truth(nodes, h)
    center = exact[:, 4, :]
    truth = np.einsum("ijk,j->ik", exact, weight)
    higher = {}
    for n in (9, 13):
        x, z = quadrature(h, n)
        higher[n] = np.einsum("ijk,j->ik", scene.truth(q0[:, None, :] + x, h), z)
    for phase, qs in enumerate(nodes):
        case = s, angle, v, phase, h
        for i in (0, 1):
            note(("max_GL9_13_value", "max_GL9_13_response")[i],
                 higher[9][phase, i] - higher[13][phase, i], case)
            note(("max_GL3_13_value", "max_GL3_13_response")[i],
                 truth[phase, i] - higher[13][phase, i], case)
        vals = np.array([check_ray(P, dP, independent[0], q, h, field, (*case, ray))
                         for ray, q in enumerate(qs)])
        for group, target, estimate in [
            ("center", center[phase], vals[4]), ("area", truth[phase], weight @ vals)
        ]:
            key = (*case, group)
            for m in ALG:
                row = rows[*key, m]
                ref = np.array([row[k] for k in ("target", "response", "sharp", "raw_response")])
                note("max_truth_delta", ref - target, key)
            r = rows[*key, "positive"]
            note("max_archive_value_delta", r["estimated"] - estimate[0], key)
            note("max_archive_response_delta", r["derivative"] - estimate[1], key)
            if group == "area":
                VALS[h].append([target[:2], higher[13][phase, :2], estimate])


def main():
    rows = load()
    for case in product(range(3), range(3), range(3), HS):
        compare(rows, *case)
    print("Checked 135 x 37^2 camera nodes and 1080 x 9 GL3 queries. No numerical failures.")
    for k, (val, case) in sorted(EXTREMA.items()):
        print(k, f"{val:.10g}", case)
    for k in ("max_truth_delta", "max_archive_value_delta", "max_P_delta", "max_J_delta",
              "max_dP_delta", "max_dJ_delta"):
        assert EXTREMA[k][0] < 1.e-10
    for k in ("max_archive_response_delta", "max_single_response_delta"):
        assert EXTREMA[k][0] < 1.e-8
    for h in HS:
        a, b, c = np.array(VALS[h]).transpose(1, 0, 2)
        assert len(a) == 216
        rms = lambda x: np.sqrt(np.mean(x**2, axis=0))
        print("h", h, "GL3-13 RMS", rms(a - b), "positive3-13 RMS", rms(c - b),
              "ref flips", sum(a[:, 1] * b[:, 1] < 0),
              "positive3 vs 13 flips", sum((b[:, 1] * c[:, 1] < 0) & (abs(b[:, 1]) > 1.e-10)))


if __name__ == "__main__":
    main()
