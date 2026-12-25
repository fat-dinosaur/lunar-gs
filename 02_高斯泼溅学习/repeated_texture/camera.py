"""RT01: public camera-only audit at the predetermined metadata overlap probe."""

from pathlib import Path
import json, os, subprocess, sys

if not __debug__:
    raise RuntimeError("assertions required")
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
ROOT = TREE.parents[2] if TREE.parent.name == "worktrees" else TREE
PIN = "d6a00021259a31ede2ca2494028fb5f672118919"
FOLDER = "04_月球数据/lalt_orbit"
PIDS = ("M1115627847LC", "M1115656261LC")


def dump(x):
    def native(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v))

    return json.dumps(x, ensure_ascii=False, default=native, allow_nan=False, indent=2) + "\n"


def cameras():
    folder = ROOT / FOLDER
    for f in ("runtime.py", "acquire.py", "plan.json", "inputs.csv"):
        ref = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PIN}:{FOLDER}/{f}"])
        assert ref.replace(b"\r\n", b"\n") == (folder / f).read_bytes().replace(b"\r\n", b"\n")
    sys.path.insert(0, str(folder))
    import runtime as rt

    assert Path(rt.__file__).resolve() == folder / "runtime.py"
    assert rt.PIDS == PIDS and rt.PROBE == (136.77, 52.91) and rt.R == 1737400
    return rt


def sample_grid(a, b, x, E, A, g):
    ua = np.array(a.project(x))
    ub = np.array(b.project(x))
    assert a.inside(*ua) and b.inside(*ub)

    def at(offset, h):
        u = ua + offset
        assert a.inside(*u)
        ray = a.ray(*u)
        d = ray.direction
        dot = E[:, 2] @ d
        moved = ray.center + ((x - ray.center) @ E[:, 2] + h) / dot * d
        assert abs((moved - x) @ E[:, 2] - h) < 1.0e-6
        p = np.array(b.project(moved))
        pred = ub + A @ offset + g * h
        return p, p - pred, bool(b.inside(*p))

    table = []
    for h in np.arange(-11000.0, 11001.0, 100.0):
        xy, err, ok = at(np.zeros(2), h)
        table.append((float(h), *xy, *err, ok))
    good = [row for row in table if row[-1]]
    assert len(good) > 0
    stats = {}
    for width in (20, 40, 80):
        errors = []
        for h in np.arange(-width, width + 1, 5.0):
            for s in (-16, 0, 16):
                for l in (-16, 0, 16):
                    _, error, ok = at(np.array([s, l]), h)
                    assert ok
                    errors.append(error)
        stats[str(width)] = dict(
            n=len(errors),
            max_norm_px=max(np.linalg.norm(errors, axis=1)),
            max_each_px=np.max(np.abs(errors), axis=0),
        )
    delta = (at(np.zeros(2), 4.0)[0] - at(np.zeros(2), -4.0)[0]) / 8
    assert np.max(abs(delta - g)) < 5e-5
    return dict(
        fixed_ray_fd=delta,
        local_by_halfwidth_m=stats,
        sweep_step_m=100,
        sweep_count=len(table),
        inside=sum(row[-1] for row in table),
        inside_minmax_sampled_m=[good[0][0], good[-1][0]],
        max_norm_inside_px=max(np.hypot(r[3], r[4]) for r in good),
        endpoint_columns_px=[table[0][1], table[-1][1]],
    )


def run():
    rt = cameras()
    x = rt.world(*rt.PROBE)
    E = rt.esu(x)
    with rt.pair(ROOT) as cams:
        a, b = [cams[k] for k in PIDS]
        records = []
        J = []
        V = []
        for cam in (a, b):
            u = cam.project(x)
            assert cam.inside(*u)
            r = cam.pose(u[1])[0] - x
            z = E.T @ r
            V.append(z / np.linalg.norm(z))
            j = rt.jacobian(cam, x, 4.0)
            alt = rt.jacobian(cam, x, 2.0)
            tilt = np.degrees(np.arctan2(np.linalg.norm(z[:2]), z[2]))
            t = z[:2] / z[2]
            assert np.linalg.norm(j[:, :2] @ t + j[:, 2]) < 2.0e-5
            J.append(j)
            meta = rt.parsed(cam.pid)
            exposure = float(meta["LINE_EXPOSURE_DURATION"].split()[0])

            def ik(key):
                return float(cams.model.sp.gdpool(f"INS{cam.id}_{key}", 0, 1)[0])

            mul, add = ik("MULTIPLI_LINE_ERROR"), ik("ADDITIVE_LINE_ERROR")
            assert abs(cam.period - (0.001 * exposure * (1 + mul) + add)) < 1e-14
            records.append(
                dict(
                    pid=cam.pid,
                    centre_px=u,
                    range_m=np.linalg.norm(r),
                    zenith_deg=tilt,
                    toward_camera_ES_per_up=t,
                    science_col_halfopen=cam.span,
                    n_lines=cam.nl,
                    raw_line_ms=exposure,
                    xml_line_ms=float(rt.parsed(cam.pid, "xml")["LINE_EXPOSURE_DURATION"].split()[0]),
                    correction_factor=1 + mul,
                    add_s=add,
                    line_s=cam.period,
                    J_px_per_m=j,
                    fd_change_px_per_m=np.max(abs(j - alt)),
                    column_line_ground_m=np.linalg.norm(np.linalg.inv(j[:, :2]), axis=0),
                )
            )
        A = J[1][:, :2] @ np.linalg.inv(J[0][:, :2])
        g = J[1][:, 2] - A @ J[0][:, 2]
        g2 = J[1][:, :2] @ (V[0][:2] / V[0][2] - V[1][:2] / V[1][2])
        assert np.linalg.norm(g - g2) < 3e-5
        detail = sample_grid(a, b, x, E, A, g)
    return dict(
        pin=PIN,
        probe=rt.PROBE,
        reference_radius_m=rt.R,
        views=records,
        crossing_deg=np.degrees(np.arccos(V[0] @ V[1])),
        A=A,
        g=g,
        g_ray=g2,
        tests=detail,
    )


if __name__ == "__main__":
    rec = run()
    if sys.argv[1:] == ["--save"]:
        (HERE / "camera.json").write_text(dump(rec), encoding="utf-8", newline="\n")
    else:
        assert not sys.argv[1:]
        assert json.loads(dump(rec)) == json.loads((HERE / "camera.json").read_text(encoding="utf-8"))
    print(dump(rec))
