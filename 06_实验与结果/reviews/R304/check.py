"""R304 deterministic checks. Standard library only, no images or scene files."""
import json
import unittest
from decimal import Decimal as D, localcontext
from itertools import product
from math import atan, cos, hypot, inf, pi, radians, sin, sqrt

import cases
import model as M
import sign
import twins


def axial_by_intersection(x, y, xr, f, baseline):
    """Intersect left and right rays in the horizontal plane. Decimal input."""
    a, b, v = x/f, xr/f, y/f
    z = baseline/(a-b)
    return a*z, v*z, z


def projection(u, v, d, theta, b=M.B):
    return -b*(u*sin(theta)+M.F*cos(theta))/d


class Tests(unittest.TestCase):
    def close(self, actual, expected, tol=2e-10):
        self.assertAlmostEqual(actual, float(expected), delta=tol)

    def inside(self, x, region):
        lo, hi = region
        self.assertLessEqual(lo-2e-10, x)
        self.assertLessEqual(x, hi+2e-10)

    def test_units_rays(self):
        # R287 metadata only. Use decimal metres and convert after intersection.
        raw = (cases.HERE.parent/"R287"/"images.json").read_text(encoding="utf-8")
        meta = json.loads(raw, parse_float=D)["metadata"]
        f, b = meta["K"][0][0], meta["baseline_m"]
        self.assertEqual(f, meta["K"][1][1])
        self.assertEqual(float(f), M.F)
        self.assertEqual(float(b*1000), M.B)
        self.assertEqual(sign.F, f)
        with localcontext() as ctx:
            ctx.prec = 48
            for d, m in product(cases.D, cases.GAPS):
                def endpoint(u, offset):
                    return axial_by_intersection(D(u), D(0), D(u-d)-offset, f, b)
                p, q = endpoint(0, 0), endpoint(m, 0)
                r, s = endpoint(m, D(".4")), endpoint(0, D("-.4"))
                row = cases.scale(d, m)
                self.close(row["Z_mm"], p[2]*1000)
                self.close(row["length_mm"], q[0]*1000)
                self.close(row["dz_second_mm"], (r[2]-p[2])*1000)
                self.close(row["dz_opposed_mm"], (r[2]-s[2])*1000)
                self.close(row["h30_second_mm"], (D(3).sqrt()*(p[2]-r[2])-r[0])*500)
                self.close(row["h30_critical_px"], m*d/(D(3).sqrt()*f))
        self.close(cases.scale(160, 4)["dz_opposed_mm"], -19.541289, 5e-7)
        self.close(cases.scale(160, 16)["length_mm"], 30.156027, 5e-7)

    def test_rotation_and_scale(self):
        rows = list(cases.table())
        self.assertEqual(len(rows), 72)
        for r in rows:
            t, a = map(radians, (r["up_deg"], r["line_deg"]))
            m, d = r["gap_px"], r["d_px"]
            h = -M.B*m*cos(a)*sin(t)/d
            self.close(r["H_mm"], h)
            self.close(r["rel_both_mm"], h*d/(d+.4))
            self.close(r["scale_plus1pct_mm"], h*1.01)
            self.inside(h, (r["both_eyes_box_lo_mm"], r["both_eyes_box_hi_mm"]))
        for m, alpha in product(cases.GAPS, (atan(.4/M.F), radians(1), radians(5))):
            r = cases.rotation(m, alpha)
            length = M.B*m/160
            self.close(r["dz_mm"], -length*sin(alpha))
            self.close(r["with_rotated_vertical_mm"], -length/2)
            self.close(r["with_old_vertical_mm"], -length*sin(pi/6-alpha))

    def test_shift_and_slope(self):
        for pose, m in product(cases.PROBES, cases.GAPS):
            a = cases.scenarios(pose, m)
            dx, _ = cases.PROBES[pose]
            self.close(a["equal_image_translation_change_h30_mm"], .5*dx*M.B/(160*161))
            self.close(a["shifted_quadratic_grid_change_dz_mm"], -.1*m*dx)
            self.assertEqual(a["shifted_edge_change_dz_mm"], -25 if dx > 0 else 25)
            self.close(a["common_disparity_change_dz_mm"], M.K*(1/(160*161)-1/((160+dx)*(161+dx))))
        for m in cases.GAPS:
            a = twins.sliding_plane(m)
            tx, _, tz = a["camera_shift_mm"]
            self.close(160*tz+.025*M.F*tx, 0)
            self.close(a["image_shift_px"][0], .4)
            for e, dx in zip(a["material_disparity_change_px"], a["image_shift_px"], strict=True):
                self.close(e, .025*dx)
            self.assertLess(a["grid_residual_px"], 1e-12)

    def test_twins(self):
        for m in cases.GAPS:
            a, b = twins.row(m)["twins"]
            self.assertGreater(a["height_mm"], 0)
            self.assertLess(b["height_mm"], 0)
            p = twins.patch(m)
            self.assertLess(max(e["max_error_px"] for e in (a, b, p)), 2e-12)
            k, t, dx = .6, .2/M.F, m/M.F
            x = (160/M.F-(1+k)*t)/(1-k)
            mu = sqrt(1+k*k-2*k*cos(2*atan(t)))
            c = M.B*t*dx/sqrt(2+.15**2)
            self.close(p["height_mm"][0], -c*(1+k)*M.F**2/(160*(160+(1-k)*m)))
            self.close(p["height_mm"][1], c/(mu*(x-t)*(x+dx-t)))
            self.assertLess(p["height_mm"][0], 0)
            self.assertGreater(p["height_mm"][1], 0)

    def test_strip_and_caps(self):
        # Interior and boundary grid, including unequal initial disparities.
        for g, d2 in product((0., .1, .8), (160., 161.)):
            a = M.bounds((12., -7.), (8., 6.), 160., d2, .4, g, cases.BOX,
                         M.up(pi/6), radians(1), (.99*M.B, 1.01*M.B))
            for i, j, dx, k, scale in product(range(-4, 5), range(-4, 5),
                                               (-.4, 0., .4), (-1, 0, 1), (.99, 1., 1.01)):
                if abs(i-j) > round(10*g):
                    continue
                t = pi/6+radians(k)
                h = projection(8+dx, 6., d2+j/10, t)-projection(12+dx, -7., 160+i/10, t)
                self.inside(h*scale, a["outer_mm"])
        self.assertEqual(M.cap((0., 0., 0.), M.up(.5), .1), (0., 0.))
        self.assertEqual(M.cap((3., 4., 0.), M.up(.5), pi), (-5., 5.))
        lo, hi = M.cap((3., 4., 0.), M.up(0.), radians(30))
        self.close(lo, -2.5)
        self.close(hi, 2.5)
        self.assertEqual(M.strip(0., 0.), [(0., 0.)])
        bad = cases.interior()
        left, centre, right = bad["heights_mm"]
        self.close(left, right)
        self.assertLess(centre, min(left, right))
        self.close(centre/left, 1+.4**2/(160*161))
        self.inside(centre, bad["certificate"]["outer_mm"])

    def test_independent_coordinate_boxes(self):
        # Nonzero vertical, horizontal, and depth components. Include all corners.
        n = (2/3, -2/3, -1/3)
        region = M.independent_boxes((6., 9.), (2., 25.), 160., 161., .4, .4, .4, n)
        def term(x, y, d, a, b, r):
            return M.B*(2*(x+a)-2*(y+b)-M.F)/(3*(d+a-r))
        values = [term(2, 25, 161, *q)-term(6, 9, 160, *p)
                  for p, q in product(product((-.4, 0., .4), repeat=3), repeat=2)]
        self.close(min(values), region[0])
        self.close(max(values), region[1])

    def test_sign(self):
        for m, lo in ((4, 170636), (16, 682546)):
            self.assertEqual(sign.bracket(m), (lo, lo+1))
            for k in (lo, lo+1):
                r = M.bounds((0., 0.), (m, 0.), 160., 160., .4, k/1e6, cases.BOX,
                             M.up(pi/6), radians(1))
                self.assertEqual(r["outer_mm"][1] < 0, k == lo)
                self.assertEqual(r["vertices_mm"][1] > 0, k > lo)

    def test_invalid(self):
        for args in ((.4, -.1), (.4, .9), (inf, 0.)):
            self.assertRaises(ValueError, M.strip, *args)
        self.assertRaises(ValueError, M.cap, (0., 0., 1.), (0., 0., 0.), .1)
        self.assertRaises(ValueError, M.point, (0., 0.), 0)
        self.assertRaises(ValueError, M.bounds, (0., 0.), (4., 0.), .4, 160., .4, .8,
                          cases.BOX, M.up(0.))
        self.assertRaises(ValueError, M.independent_boxes, (0., 0.), (4., 0.), .8, 160., .4, .4, .4,
                          M.up(0.))

    def test_artifacts(self):
        for name, content in cases.outputs().items():
            self.assertEqual((cases.HERE/name).read_text(encoding="utf-8"), content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
