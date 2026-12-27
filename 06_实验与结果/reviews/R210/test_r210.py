"""Certificate regressions and a separate ray-space quadrature smoke test."""
import json
import math
import unittest

import boxes
import coarse
import decision
import field
import offset


def observation(g, x, y, j, sign):
    # No change of variables here. Invert directly at ray-space nodes.
    def center(a):
        return (a.a+a.b)/(2*boxes.S)
    b, c = center(g.b[j]), center(g.c)
    z = 0.0
    for _ in range(10):
        z = sign*2*math.exp(-((x+b*z)**2+(y+c*z)**2)/2048)
    X, Y = x+b*z, y+c*z
    p, q = -X*z/1024, -Y*z/1024
    def incidence(vec):
        return center(vec[2])-p*center(vec[0])-q*center(vec[1])
    i, e = incidence(g.sun[j]), incidence(g.view[j])
    f = (1+math.sin(.8*X+1.3*Y))/2
    return math.exp(math.sin(1.2*X-2*Y))*(f*i/math.hypot(1, p, q)+(1-f)*i/(i+e))


def readout(label, sign):
    h, _, _ = decision.layout(label)
    h = float(h)
    g = boxes.Geometry(".3" if label == "original" else ".5")
    dx, dy = (.19, -.17) if label == "original" else (-.049, .14)
    offsets = [(k-1.5)*h/4 for k in range(4)]
    vals = {}
    for j, x in decision.requests(label):
        total = sum(observation(g, x*h+a+dx, b+dy, j-1, sign) for a in offsets for b in offsets)
        vals[j, x] = total*h*h/16*(13 if j == 3 else 1)
    return vals


class Checks(unittest.TestCase):
    def test_geometry_and_tables(self):
        stats = boxes.certify()
        self.assertEqual(json.loads(json.dumps(stats)), json.loads((boxes.HERE/"certificate.json").read_bytes()))
        self.assertEqual(stats["weights"], decision.SHA)
        for key, plan in boxes.plans():
            step, center, n = decision.layout(key)
            self.assertEqual((step, center, n), (boxes.F(plan["step"]), plan["mid"], plan["count"]))
            self.assertEqual(len(set(decision.requests(key))), 6*n)

    def test_direct_box_quadrature(self):
        # The two endpoint error patterns of a double difference.
        for label in ("original", "middle"):
            for sign, name in ((1, "H"), (0, "O"), (-1, "P")):
                values = readout(label, sign)
                for e in (.01, -.01):
                    noisy = {(j, x): v*math.exp(e if (x < 0) == (j == 3) else -e)
                             for (j, x), v in values.items()}
                    self.assertEqual(decision.decide(noisy, label), name)

    def test_coarse(self):
        self.assertEqual(coarse.certify(), json.loads((boxes.HERE/"coarse.json").read_bytes()))
        with self.assertRaises(ArithmeticError):
            coarse.design(".5", ".75", "1")

    def test_offset(self):
        self.assertEqual(offset.certify(), json.loads((boxes.HERE/"offset.json").read_bytes()))

    def test_fixed_row(self):
        atoms = json.loads((boxes.HERE/"row0.json").read_bytes())
        archive = json.loads((boxes.HERE/"field.json").read_bytes())
        self.assertEqual(field.verify_row(0, atoms), archive["central"])
        self.assertEqual(field.digest_atoms(atoms), archive["center_sha"])
        with self.assertRaises(ArithmeticError):
            field.verify_row(0, atoms[:10])

    def test_leak(self):
        # A nonzero old term outside the new support cannot be skipped.
        row = (1, (0, 0, -1), (boxes.ONE, boxes.ONE), 0, 1)
        self.assertEqual(boxes.bound([row], [[1], [1], [1]])[0][0], 0)
        with self.assertRaises(ArithmeticError):
            boxes.bound([row], [[-1], [1], [1]])

    def test_reject(self):
        self.assertIsNone(decision.decide({}))
        for bad in (0, -1, None, float("nan")):
            self.assertIsNone(decision.decide(dict.fromkeys(decision.requests(), bad)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
