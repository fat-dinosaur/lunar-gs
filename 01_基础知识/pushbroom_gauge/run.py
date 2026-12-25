"""PG01: check or generate a fixed synthetic audit. No image or target products."""
import argparse
import csv
import io
import json
from pathlib import Path
import platform

import numpy as np
from numpy.linalg import norm
import scipy

from certificate import finite, smooth, forward
from rays import HERE, pb, PIDS, Model, centres, observe, sources
from tests import Experiment, camera_info

GROUPS = {"2011": [0, 1], "2013": [2, 3], "four": [0, 1, 2, 3]}


def compare_family(models, label, step_alt):
    e = Experiment(observe(models))
    details = e.full()
    joint = smooth(e)
    joint["forward"] = forward(e, joint["angular_vectors_urad"], measure=True)
    alternate = Experiment(observe(step_alt))
    alternate_forward = forward(alternate, joint["angular_vectors_urad"])
    joint["step_010_forward"] = alternate_forward
    assert abs(alternate_forward["target"]["rms_px"]-joint["forward"]["target"]["rms_px"]) < 1e-5
    assert joint["converged"] and max(joint["amplitudes_urad"]) < 20
    if label != "four":
        assert joint["forward"]["target"]["rms_px"] < 1e-5
    else:
        assert joint["forward"]["target"]["rms_px"] < .001
    assert joint["forward"]["similar"]["rms_px"] > .001
    details.update(smooth=joint,
                   constant_only=finite(e, px=0.), changing=finite(e),
                   reference_lines=[ob.uv[0, 1] for ob in e.obs],
                   cameras=[o.model.cam.pid for o in e.obs],
                   step_010_zero=alternate.zero)
    return details


def grid_case(label, models, data, main):
    obs, _, _, _ = data
    e = Experiment(data)
    info = camera_info(models)
    check = finite(e)["checks"]
    no_jitter = finite(e, px=0.)["checks"]
    result = e.jitter()
    # One fixed continuous law in each camera. No recentering the phase locally.
    vec = np.array(main["smooth"]["angular_vectors_urad"])*1e-6
    secondary = []
    phases = []
    for i, ob in enumerate(obs[1:], 1):
        dt = (ob.uv[:, 1]-main["reference_lines"][i])*ob.model.period
        arg = 2*np.pi*6*dt
        phases.append(np.degrees(arg[0]))
        angle = np.outer(np.cos(arg)-1, np.r_[vec[i-1], 0.])
        secondary.append(ob.adjust(rotation=angle))
    propagated = e.calc([obs[0].nominal, *secondary])
    assert propagated["max_abs_height_m"] < 12
    D, E, N = propagated["depth_changes_m"]
    return dict(group=label, angle_deg=info["baseline_angle_deg"],
                pair_limit_deg=info["affine_angle_threshold_deg"],
                g_col_px_m=info["g_px_per_m"][0], g_line_px_m=info["g_px_per_m"][1],
                row_gradient=info["required_row_gradient"],
                zero_max_m=e.zero["best_max_gap_m"],
                east_excluded=int(check[1]["excluded"]),
                east_peak_miss_urad=check[1]["necessary_peak_miss_urad"],
                fixed_excluded=int(no_jitter[0]["excluded"]),
                ring_hit_urad=result.get("reached", {}).get("amplitude_urad"),
                secondary_phase_deg=phases[0], shared_ring_mm=1000*D,
                shared_east_mm=1000*E, shared_north_mm=1000*N,
                shared_gap_rms_mm=1000*propagated["rms_best_m"])


def run(cache):
    hashes = sources(cache)
    rows, main = [], {}
    locations = list(centres())
    _, pt, axes = locations[12]
    with pb.camera_set(cache) as pool:
        cams = [pool[k] for k in PIDS]
        nominal = [Model(c, pt, axes) for c in cams]
        alternative = [Model(c, pt, axes, .10, .25) for c in cams]
        for name, idx in GROUPS.items():
            group = [nominal[i] for i in idx]
            main[name] = compare_family(group, name, [alternative[i] for i in idx])
            if name != "four":
                main[name]["affine"] = camera_info(group)
        for loc, pt, axes in locations:
            models = [Model(c, pt, axes) for c in cams]
            for name in ["2011", "2013"]:
                group = [models[i] for i in GROUPS[name]]
                data = observe(group, full=False)
                row = grid_case(name, group, data, main[name])
                rows.append(dict(id=loc, **row))
    assert len(rows) == 50
    state = dict(inputs=hashes, cases=main,
                 versions=[platform.python_version(), np.__version__,
                           scipy.__version__, pb.sp.__version__])
    return state, rows


def compare(a, b, path=""):
    if isinstance(b, dict):
        assert set(a) == set(b), path
        for key, value in b.items():
            if key != "versions":
                compare(a[key], value, path+"/"+key)
    elif isinstance(b, list):
        for p, q in zip(a, b, strict=True):
            compare(p, q, path)
    elif isinstance(b, float):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-6, err_msg=path)
    else:
        assert a == b, (path, a, b)


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Path to local/orbit")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    obj, grid = run(args.cache)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(grid[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(grid)
    j = json.dumps(obj, default=native, ensure_ascii=False, indent=2, allow_nan=False)
    files = (HERE/"evidence.json", HERE/"grid.csv")
    if args.save:
        files[0].write_text(j+"\n", encoding="utf8", newline="\n")
        files[1].write_text(out.getvalue(), encoding="utf8", newline="\n")
        print("PG01 saved")
    else:
        compare(json.loads(j), json.loads(files[0].read_text(encoding="utf8")))
        with files[1].open(encoding="utf8", newline="") as previous:
            for row, expected in zip(grid, csv.DictReader(previous), strict=True):
                assert set(row) == set(expected)
                for k, v in expected.items():
                    if k in ("group", "id"):
                        assert row[k] == v
                    elif not v:
                        assert row[k] is None
                    else:
                        compare(row[k], float(v), k)
        print("PG01 OK: kernels, four views, 25 x 2 groups, synthetic points only")
