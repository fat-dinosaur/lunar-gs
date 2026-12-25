"""只生成内存人工曲面和构造图。不接入任何文件输入。"""
import csv
import io

import numpy as np

from aperture import EAST, SOUTH, MASS, STEP, station_amplitudes
from pairs import METHODS, Beam, Edge, overview, rows

FULL = np.ones((129, 129), dtype=bool)
WT = STEP**2/MASS
FIXTURES = (
    ("zero", "flat", 0., 0.),
    ("common_offset", "flat", 1., 1.),
    ("opposite_offsets", "flat", 1., -1.),
    ("unequal_offsets", "flat", 1., .8),
    ("constant_quarter", "flat", .25, .25),
    ("hidden_ramps", "ramp", .25, .25),
    ("pure_ramps", "ramp", 0., 0.),
    ("center_only", "hat", -WT, 0.),
    ("disk_only", "negative_hat", 1., 0.),
    ("reversal", "hat", -.4, 0.),
    ("missing_a", "missing", 1., -1.),
)


def vec(delta):
    return tuple(float(delta) if m == "gs" else 0. for m in METHODS)


def spot(i, xy, d, t, orbit=1, frame=1, index=None):
    return Beam(f"p{i}", orbit, f"s{orbit}", frame, index or i, xy,
                None if d is None else vec(d), None if t is None else vec(t),
                "incomplete" if d is None else "")


def artificial(kind, a, b):
    """两束相距 48 m，盘面用解析读数给出，后与积分引擎交叉核算。"""
    u, v = (-24., 0.), (24., 0.)
    z = np.where(EAST < 0., a, b)
    ta, tb, da, db = a, b, a, b
    mask = FULL.copy()
    if kind == "ramp":
        z += .6*np.where(EAST < 0., EAST-u[0], EAST-v[0])
    if kind in ("hat", "negative_hat"):
        sign = 1 if kind == "hat" else -1
        z[64, 48] += sign
        da += sign*WT
        ta += sign
    if kind == "missing":
        mask[64, 48] = False
        ta = da = None
    beams = [spot(1, u, da, ta), spot(2, v, db, tb)]
    heights = {m: z if m == "gs" else np.zeros_like(z) for m in METHODS}
    edges = [Edge("p1", "p2", 1, 6)]
    return beams, heights, edges, mask


def mechanisms():
    out = []
    for name, kind, a, b in FIXTURES:
        beams, heights, edges, mask = artificial(kind, a, b)
        amps = station_amplitudes(beams, heights, mask, "inverse")
        result, = rows(beams, edges, "inverse", amps)
        keys = ("active", "d_a", "d_b", "t_a", "t_b", "A", "A_lower", "C", "D", "signed",
                "disc_loss", "move_loss", "D_point")
        out.append(dict(example=name, **{k: result[k] for k in keys}))
    return out


def example_graph(missing=()):
    # 人工两轨，每轨质量 1/2。第一轨一个共享三角形，两箱分别 2 和 1 条边。
    delta = [1., 1., -1., 0., 1.]
    coords = [(0., 0.), (30., 0.), (60., 12.), (0., 0.), (30., 0.)]
    beam, amp = [], {}
    for i, (xy, d) in enumerate(zip(coords, delta), 1):
        z = None if i in missing else d
        beam.append(spot(i, xy, z, z, orbit=1 if i <= 3 else 2, index=i if i <= 3 else i-3))
        if z is not None:
            amp[f"p{i}"] = abs(z)
    edges = [Edge("p1", "p2", 8, 6), Edge("p1", "p3", 8, 6),
             Edge("p2", "p3", 4, 7), Edge("p4", "p5", 2, 6)]
    return rows(beam, edges, amplitudes=amp)


def mass_examples():
    result = []
    for name, missing in (("all", ()), ("lost_1", (1,)), ("lost_3", (3,)),
                          ("lost_4", (4,)), ("lost_all", (1, 2, 3, 4, 5))):
        s = overview(example_graph(missing), (1, 2))
        cond, equal = s["conditional"], s["equal_orbit_conditional"]
        result.append(dict(example=name, planned=s["n"], active=s["usable"], mass=s["active_mass"],
                           rank=s["active_graph"]["rank"], redundant=s["active_graph"]["redundant"],
                           fixed_D=s["fixed"]["D"], conditional_D=None if cond is None else cond["D"],
                           equal_orbit_D=None if equal is None else equal["D"], full_D=s["full_cap_m"]))
    return result


def tables():
    for name, table in (("mechanisms", mechanisms()), ("masses", mass_examples())):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        yield name, buf.getvalue()


if __name__ == "__main__":
    for title, data in tables():
        print(title)
        print(data, end="")
