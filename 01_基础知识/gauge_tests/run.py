"""GT01: point-only comparisons, deterministic envelopes and paired alternatives."""
import argparse
import csv
import io
import json
from pathlib import Path
import platform

import numpy as np
from numpy.linalg import norm
import scipy

from sensor import (HERE, PG, ROOT, centres, capture, harmonic, intersect, layout, measures,
                    pair_ids, pb, Sensor, sources, terrain)
from envelope import bound
from pairs import epipolar_price, noise_gain, signed_worlds
from estimator import self_test
from rays import digest  # Imported indirectly only after the kernel loader path is configured.

COEFFICIENTS = {"2011": [-8.2, -.023, 0.], "2013": [-1.376, -.0042, 0.]}


def trial(f, sec, z, vec, phase=0., freq=6., other=None):
    law = harmonic(sec, vec, freq, phase)
    ref = capture(f, sec, z, law, other)
    h, gap, _ = intersect(ref, sec)
    true = measures(z)
    obs = measures(h)
    errors = (obs-true[0])*1000
    actual = np.max(norm(law(sec.uv[:, 1]), axis=1))
    return ref, dict(ground_m=true, estimated_m=obs, errors_mm=errors,
                     relative_error_mm=1000*(obs[-1]-true[-1]),
                     largest_offset_urad=actual*1e6,
                     max_nominal_gap_mm=1000*max(norm(gap, axis=1)))


def offset_checks(axes):
    """Exact cancellation for row-wise arbitrary affine displacements in the local model."""
    x = np.arange(17)
    target = 800+np.sin(x)*15
    detector = np.vstack((target, target-60, target+60))
    fake = np.cos(7*x)+np.sin(3*x)*detector
    np.testing.assert_allclose(fake[0]-.5*fake[1]-.5*fake[2], 0., atol=1e-10, rtol=0)
    assert norm(axes.T@axes-np.eye(3)) < 1e-10


def g13(f, g, sec, label, rng, ctr, axes):
    vec = COEFFICIENTS[label]
    clean_ref, clean = trial(f, sec, terrain(), np.zeros(3))
    assert max(abs(clean["estimated_m"]-clean["ground_m"])) < 1e-5
    raw_ref, stress = trial(f, sec, terrain(), vec)
    axial_law = harmonic(sec, [vec[0], 0., 0.])
    xonly_ref = capture(f, sec, terrain(), axial_law)
    exact = epipolar_price(xonly_ref, sec)
    assert np.max(abs(exact["line_only_m"]-measures(terrain()))) < 1e-5
    effect = {}
    tests = [
        ("guard_40mm", sec, terrain(guards=(.04, .04)), vec, 0., 6., None),
        ("guard_opposed", sec, terrain(guards=(-.04, .04)), vec, 0., 6., None),
        ("one_true_320mm", sec, terrain(asym=0., isolated=.32), vec, 0., 6., None),
        ("offset_6_lines", layout(g, 6.), terrain(), [9., 0., 0.], 1.2, 12., None),
        ("aligned_12hz", sec, terrain(), [9., 0., 0.], 1.2, 12., None),
        ("ref_changed", sec, terrain(), vec, 0., 6., [8., 0., 0.]),
        ("unseen_axis", sec, terrain(), [2., -5., 8.], .3, 11., None),
    ]
    for name, stripe, z, direction, phase, freq, other in tests:
        observed, row = trial(f, stripe, z, direction, phase, freq, other)
        if other is None:
            row["geometric_bound_mm"] = bound(observed, stripe)["relative_bound_mm"]
            assert abs(row["relative_error_mm"]) <= row["geometric_bound_mm"] + .01
        effect[name] = row
    # A height blunder and a true height excursion need different estimands.
    clean_h = intersect(clean_ref, sec)[0]
    clean_h[1] += .32
    effect["one_blunder_320mm"] = dict(errors_mm=(measures(clean_h)-clean["ground_m"][0])*1000)
    # Retain the full same-pixel pair and an independent projection-window check.
    other_f, other_g = [Sensor(camera.cam, ctr, axes, step=.12) for camera in (f, g)]
    return dict(cameras=[f.cam.pid, g.cam.pid], coefficient_urad=vec,
                column_offset_px=sec.uv[34, 0]-sec.uv[0, 0], zero=clean,
                asymmetric=stress, controls=effect, angles=bound(raw_ref, sec),
                conditional_example=self_test(raw_ref, sec),
                line_only=exact,
                noise=noise_gain(clean_ref, sec, rng), worlds=signed_worlds(f, sec, vec),
                step012_worlds=signed_worlds(other_f, layout(other_g), vec))


def make_grid(cache):
    hashes = sources(cache)
    hashes["text_lf"] = {k: v for k, v in hashes["text_lf"].items()
                         if not k.startswith("01_基础知识/pushbroom_gauge/")}
    for path in [HERE/"protocol.md", PG/"rays.py", *sorted(HERE.glob("*.py"))]:
        hashes["text_lf"][path.relative_to(ROOT).as_posix()] = digest(path)
    rows = []
    main = {}
    rng = np.random.default_rng(2601)
    with pb.camera_set(cache) as pool:
        for ident, ctr, axes in centres():
            offset_checks(axes)
            for label, pids in pair_ids().items():
                first, second = [Sensor(pool[pid], ctr, axes) for pid in pids]
                sec = layout(second)
                for name, amp in [("round", 0.), ("unequal", .03)]:
                    ref, row = trial(first, sec, terrain(amp), COEFFICIENTS[label])
                    assert row["largest_offset_urad"] < 20.
                    check = bound(ref, sec)
                    assert abs(row["relative_error_mm"]) < check["relative_bound_mm"]+.01
                    field = dict(zip(["ring_mm", "ew_mm", "ns_mm", "median_mm", "three_mm"],
                                     row["errors_mm"], strict=True))
                    rows.append(dict(id=ident, pair=label, shape=name, **field,
                                     cap20_mm=check["relative_bound_mm"],
                                     aligned_mm=check["aligned_replay_mm"],
                                     peak_gap_mm=row["max_nominal_gap_mm"]))
                if ident == "g13":
                    main[label] = g13(first, second, sec, label, rng, ctr, axes)
        assert len(rows) == 100
    return rows, dict(inputs=hashes, versions=[platform.python_version(), np.__version__,
                                               scipy.__version__, pb.sp.__version__], g13=main)


def verify(a, b):
    if isinstance(b, list):
        for x, y in zip(a, b, strict=True):
            verify(x, y)
    elif isinstance(b, dict):
        assert set(a) == set(b)
        for k in b:
            if k != "versions":
                verify(a[k], b[k])
    elif isinstance(b, float):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-6)
    else:
        assert a == b, (a, b)


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("need Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    trials, data = make_grid(args.cache)
    output = io.StringIO()
    writer = csv.DictWriter(output, list(trials[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(trials)
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=native)
    trial_file, result = HERE/"grid.csv", HERE/"evidence.json"
    if args.save:
        trial_file.write_text(output.getvalue(), encoding="utf8", newline="\n")
        result.write_text(text+"\n", encoding="utf8", newline="\n")
        print("GT01 saved")
    else:
        verify(json.loads(text), json.loads(result.read_text(encoding="utf8")))
        with trial_file.open(encoding="utf8", newline="") as f:
            for row, prev in zip(trials, csv.DictReader(f), strict=True):
                assert set(row) == set(prev)
                for key, value in row.items():
                    verify(value, prev[key] if isinstance(value, str) else float(prev[key]))
        print("GT01 OK: 100 trials, bounded rotations, two-world stress, kernels and hashes")
