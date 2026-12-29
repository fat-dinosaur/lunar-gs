"""R304. Synthetic configurations only. Run with Python 3.12 and -B -S."""
import argparse
import csv
import io
import json
from itertools import product
from math import atan, cos, radians, sin, tan
from pathlib import Path

from model import B, F, K, add, bounds, cap, dot, independent_boxes, mul, point, rotate_y, segment, sub, unit, up
from twins import examples, proj

HERE = Path(__file__).resolve().parent
P = (0., 0.)
D = (80, 160, 320)
GAPS = (4, 16)
EPS = .4
COMMON = ((0., 0.),)
BOX = tuple(product((-EPS, EPS), repeat=2))
# Rounded apparent trends quoted in R287/README.md. Never treat as paired eye differences.
PROBES = {"A": (.473, .170), "B": (-.017, .081), "C": (.393, -.164)}


def scale(d, m):
    z = K/d
    v = segment(P, (m, 0.), d, d+EPS)
    v0 = segment(P, (m, 0.), d, d)
    opposite = segment(P, (m, 0.), d-EPS, d+EPS)
    n = up(radians(30))
    return dict(d_px=d, gap_px=m, Z_mm=z, length_mm=v0[0],
                dz_second_mm=v[2], dz_opposed_mm=opposite[2],
                h30_mm=dot(n, v0), h30_second_mm=dot(n, v),
                h30_critical_px=m*d*tan(radians(30))/F,
                h30_independent_equal_bound_mm=independent_boxes(P, (m, 0.), d, d, 0, 0, EPS, n))


def table():
    """Each row holds one direction, endpoint baseline and assumed vertical."""
    for d, m, beta, angle in product(D, GAPS, (0, 45, 90), (0, 30, 60, 90)):
        q = (m*cos(radians(beta)), m*sin(radians(beta)))
        n = up(radians(angle))
        v = segment(P, q, d, d)
        h = dot(n, v)
        fields = dict(d_px=d, gap_px=m, line_deg=beta, up_deg=angle, H_mm=h,
                      rel_both_mm=dot(n, segment(P, q, d+EPS, d+EPS)),
                      rel_second_mm=dot(n, segment(P, q, d, d+EPS)),
                      rel_opposed_mm=dot(n, segment(P, q, d-EPS, d+EPS)),
                      scale_plus1pct_mm=1.01*h)
        for name, (lo, hi) in [
            ("tilt1", cap(v, n, radians(1))),
            ("tilt5", cap(v, n, radians(5))),
            ("right_box", independent_boxes(P, q, d, d, 0, 0, EPS, n)),
            ("both_eyes_box", independent_boxes(P, q, d, d, EPS, EPS, EPS, n)),
            ("shared", bounds(P, q, d, d, EPS, 0., BOX, n, radians(1), (.99*B, 1.01*B))["outer_mm"]),
            ("strip", bounds(P, q, d, d, EPS, .1, BOX, n, radians(1), (.99*B, 1.01*B))["outer_mm"]),
        ]:
            fields[name+"_lo_mm"], fields[name+"_hi_mm"] = lo, hi
        yield fields


def rotation(m, alpha, d=160.):
    """Turn the rig, keep both world points fixed. alpha acts on the coordinate vectors."""
    n = up(radians(30))
    p = point(P, d)
    q = point((m, 0.), d)
    u, v = (rotate_y(x, alpha) for x in (p, q))
    new = sub(v, u)
    return dict(m_px=m, angle_rad=alpha, first_du_px=proj(u)[0],
                second_du_px=proj(v)[0]-m, first_dd_px=K/u[2]-d,
                second_dd_px=K/v[2]-d, dz_mm=new[2],
                original_mm=dot(n, sub(q, p)), with_old_vertical_mm=dot(n, new),
                with_rotated_vertical_mm=dot(rotate_y(n, alpha), new))


def scenarios(pose, m, d=160.):
    """Alternative perturbations, never inferred measurements of pose or relative error."""
    du, dv = PROBES[pose]
    q = (m, 0.)
    c = (du, dv)
    n = up(radians(30))
    v0 = segment(P, q, d, d+1.)
    v = segment(c, add(q, c), d, d+1.)
    # Z(u)=K/d+s*u+0.5*k*u^2 in mm. Exact pullback for rigid image translation.
    def z(u, k=.10):
        return K/d+u*.6+k*u*u/2
    grid = (z(m-du)-z(-du))-(z(m)-z(0))
    # A jump at the endpoint for either sign of the shift.
    jump = (m+(m-du))/2
    def step(u):
        return 25.*int(u >= jump)
    mismatch = (step(m-du)-step(-du))-(step(m)-step(0))
    return dict(source_magnitude_only=pose, c_px=c, m_px=m,
                equal_image_translation_change_h30_mm=dot(n, sub(v, v0)),
                common_disparity_change_dz_mm=segment(P, q, d+du, d+1+du)[2]-v0[2],
                alternative_one_end_relative_only_dz_mm=K/(d+du)-K/d,
                shifted_quadratic_grid_change_dz_mm=grid, shifted_edge_change_dz_mm=mismatch)


def interior():
    d1, d2, m = 160., 161., 16.
    ratio = (d2*d2-EPS**2)/(d1*d1-EPS**2)
    n = unit((-F*(ratio-1)/m, 0., -1.))
    r = bounds(P, (m, 0.), d1, d2, EPS, 0., COMMON, n)
    h = [dot(n, segment(P, (m, 0.), d1+e, d2+e)) for e in (-EPS, 0., EPS)]
    return dict(n=n, offset_px=[-EPS, 0., EPS], heights_mm=h, certificate=r)


def calculate():
    return dict(camera=dict(f_px=F, b_mm=B, fb=K),
                equal_depth=[scale(d, m) for d, m in product(D, GAPS)],
                common_bias_control_mm=K/(161+EPS)-K/(160+EPS)-(K/161-K/160),
                guards=[dict(m_px=m, gamma_px=g,
                             **bounds(P, (m, 0.), 160., 160., EPS, g, BOX, up(radians(30)),
                                      radians(1), (.99*B, 1.01*B)))
                        for m, g in product(GAPS, (0., .1, .8))],
                rotation=[rotation(m, alpha) for m, alpha in product(GAPS, (atan(EPS/F), radians(1), radians(5)))],
                probe=[scenarios(k, m) for k, m in product(PROBES, GAPS)],
                interior=interior(), ambiguity=examples())


def outputs():
    result = json.dumps(calculate(), ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    rows = list(table())
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: format(v, ".10f") if isinstance(v, float) else v for k, v in row.items()})
    return {"cases.json": result, "sweep.csv": f.getvalue()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    args = ap.parse_args()
    for file, text in outputs().items():
        p = HERE/file
        if args.create:
            with p.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        if p.read_text(encoding="utf-8") != text:
            raise ArithmeticError(file)
        print(file, "OK")
