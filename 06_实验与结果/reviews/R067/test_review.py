"""R067 counterexamples. Only here are candidate code and checker used together."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))

import b_check as B
import a_check as A
from review import public_record, literal, encode, _group
from generate_dev import predict, A as submitted_a, B as submitted_b
from b_check import ref
from prefix_check import replay


def development():
    r = next(r for r in _group(bytes(range(32)), 2) if r["case"] == 28)
    y, z = [r[k][4:13].tolist() for k in ("y", "z")]
    return dict(y=y, z=z, eps=r["eps"], id=[2, 28, 4], **predict(y, z, r["eps"]))


def shift_labels(original):
    change = deepcopy(original)
    proof = change["cert"]
    sides = [[], []]
    left, right = -1024, 1024
    for part in proof["cuts"]:
        part["kind"] = "affine"
        l, r = part["ticks"][0], part["ticks"][-1]
        if l == left:
            sides[0].append(part)
            left = r
        elif r == right:
            sides[1].append(part)
            right = l
        else:
            raise AssertionError("unattached")
    proof["cuts"] = [c for pair in zip(*sides, strict=True) for c in pair]
    proof["inflated"] = [-.5, .5]
    return change


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = development()
        cls.args = tuple(cls.record[k] for k in ("y", "z", "eps"))

    def test_labels_are_not_a_run_commitment(self):
        old, new = self.record, shift_labels(self.record)
        self.assertEqual(old["cert"]["inflated"], [-.5, -286/2048])
        self.assertEqual(new["cert"]["inflated"], [-.5, .5])
        endpoints = [submitted_b.verify(*self.args, doc["cert"]) for doc in (old, new)]
        self.assertEqual(endpoints[0], endpoints[1])
        self.assertEqual(endpoints[0], (-792/2048, -753/2048))
        self.assertEqual(B.verify(*self.args, new["cert"])["interval"], endpoints[0])
        replay(old)
        with self.assertRaisesRegex(ValueError, "inflated history mismatch"):
            replay(new)
        raw, changed = public_record(old), public_record(new)
        pin = sha256(raw).hexdigest()
        B.check_record(*self.args, raw, pin)
        with self.assertRaisesRegex(ValueError, "record pin"):
            B.check_record(*self.args, changed, pin)
        print("development baseline mutation", old["id"], old["cert"]["inflated"],
              new["cert"]["inflated"], endpoints[0], pin, sha256(changed).hexdigest())

    def test_tamper(self):
        c = self.record["cert"]
        variants = []
        for change in (dict(gain=[.75, .75]), dict(interval=[.5, .5]), dict(mode="difference"),
                       dict(status="unknown"), dict(inflated=[-.5, .5]), dict(cuts=[])):
            variants.append(c | change)
        for mod in (dict(ticks=[0, 0]), dict(ticks=[-1025, 0]), dict(ticks=[0, True]),
                    dict(column=[0]*18), dict(column=[True]+[0]*17),
                    dict(column=[1 << 23, 1]+[0]*16), dict(ticks=[-1024, 1024])):
            failed = deepcopy(c)
            failed["cuts"][0].update(mod)
            variants.append(failed)
        for variant in variants:
            with self.assertRaises(ValueError):
                B.verify(*self.args, variant)
        with self.assertRaises(ValueError):
            B.decode('{"cuts":[],"cuts":[]}')
        with self.assertRaises(ValueError):
            B.decode('{"gain":NaN}')

    def test_rebinding(self):
        wire = public_record(self.record)
        y, z, e = self.args
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            B.check_record(y, z, 2*e, wire, sha256(wire).hexdigest())
        # Alter a reported joint endpoint without changing the proof.
        record = B.decode(wire)
        record["v"]["joint"] = [-.5, .5]
        wire = encode(record)
        with self.assertRaisesRegex(ValueError, "closed intersection"):
            B.check_record(y, z, e, wire, sha256(wire).hexdigest())

    def test_intermediate_gain_not_endpoints_only(self):
        scene = dict(edges64=[32], values262144=[2**18, 0], modes=[])
        y = [(x//(ref.W//2**48))/2**48 for x in ref.ideal(scene, 0)[4:13]]
        e = F(1, 2**28)
        # For opposite contrast columns the kernel cancels at d=0. At a fixed
        # reciprocal gain each endpoint is contradicted by ONE of the two columns.
        contrast = F(y[4])-F(y[5])
        for t in (F(4, 5), F(4, 3)):
            self.assertGreater(abs(t-1)*contrast-2*e*(1+t), F(1, 100))
        for sign in (-1, 1):
            q = [0]*4+[sign, -sign, 0, 0, 0]
            col = [-v for v in q]+q
            self.assertEqual(literal(col, 0), 0)
            val, _, _ = B.lower15(col, "affine", *B.observations(y, y, e))
            self.assertLess(val, 0)
        for bounds in submitted_a.comparisons(y, y, float(e)):
            self.assertTrue(bounds[0] <= 0 <= bounds[1])
        proof = submitted_b.certify(y, y, float(e))
        l, h = B.verify(y, y, float(e), proof)["interval"]
        self.assertTrue(l <= 0 <= h)

    def test_wrong_noise_scaling(self):
        # True constant 1/2, gain 3/4 and offset -1/8. Both errors saturate.
        eps = F(1, 1024)
        y, z = [F(1, 2)+eps]*9, [F(1, 4)-eps]*9
        c = ([1]+[0]*8)+([-1]+[0]*8)
        values = B.observations(y, z, eps)
        self.assertEqual(B.lower15(c, "affine", *values)[0], 0)
        # Incorrectly charging eps instead of t*eps gives a strictly wrong deletion.
        spatial = 2*(F(26, ref.S)+F(1, 2**56)+F(9, 32*ref.H**2))
        wrong = eps/3 - F(literal(c, 1), ref.S*ref.H)-spatial-F(9, 64*ref.D**2)
        self.assertGreater(wrong, 0)
        print("invalid unscaled noise margin", float(wrong))
        with self.assertRaisesRegex(ValueError, "unproved"):
            B.separate(c, "affine", [0, 1], values)

    def test_unclipped_and_degenerate(self):
        for h, gain, bias in ((.0625, .75, -.125), (.9375, 1.25, .125)):
            for n in (9, 17):
                y, z = [h]*n, [gain*h+bias]*n
                self.assertFalse(0 <= z[0] <= 1)
                ab = submitted_a.comparisons(y, z, 2**-28)
                self.assertEqual(ab, ((-.5, .5),)*3)
                A.audit(y, z, 2**-28, ab)
                cert = submitted_b.certify(y, z, 2**-28)
                bounds = B.verify(y, z, 2**-28, cert)
                self.assertEqual(bounds["interval"], (-.5, .5))
                self.assertTrue(bounds["gain"][0] <= gain <= bounds["gain"][1])

    def test_strips_and_mass(self):
        # One gain parameter must simultaneously exceed 1/4 and stay below 1/10.
        lines = ref.np.array([[5, -2], [-15, 18], [0, 0], [0, 0]], dtype="int64")
        self.assertFalse(A.excludes(lines, False))
        self.assertTrue(A.excludes(lines, True))
        # At exact contact with no strict separation both must keep the point.
        lines[0] = [2, -2]
        lines[1] = [-18, 18]
        self.assertFalse(A.excludes(lines, True))
        # Check the exact upper edge with unequal endpoint masses; naive time
        # interpolation would produce 3 instead of 4 and cut the true value.
        pi = ref.np.array([[[0], [0], [0], [0]], [[6], [6], [6], [6]]], dtype="int64")
        mass = ref.np.array([[1], [2]], dtype="int64")
        q = A.subcell((pi, mass, ref.np.array([0]), None), 0, 2048, False)
        self.assertEqual(q[:, 0].tolist(), [0, 0, 4, 4])
        self.assertGreater(q[2, 0], 3)

    def test_caps_and_gaps(self):
        # A missing elementary interval cannot be filled by adjacent closed exclusions.
        state, ends = B.remaining(B.FULL ^ (1 << 1023))
        self.assertEqual((state, ends), ("bounded", (-1, 0)))
        self.assertEqual(B.remaining(B.FULL), ("conflict", (-1024, 1024)))
        self.assertEqual(B.remaining(0), ("unknown", (-1024, 1024)))
        with self.assertRaisesRegex(ValueError, "nonzero offset"):
            B.lower15([1]*18, "difference", *B.observations(*self.args))
        with self.assertRaisesRegex(ValueError, "numeric endpoint"):
            B.equals([False, .5], (0, 1024), 2048)

    def test_finite_signed_endpoints(self):
        # Exact half-ties, opposite boundaries, non-dyadic rational noise, all phases.
        c = [0]*9+[1 << 23]+[0]*8
        t = [-1024]+list(range(-7, 1))+[1024]
        self.assertEqual(ref.supports(c, t), [literal(c, x) for x in t])
        y = [F(1, 2)+F(1, 2**33)]*9
        v, e, s = B.observations(y, y, F(1, 1001))
        self.assertEqual(F(e, s), F(1, 1001))
        self.assertEqual(F(v[0], s), y[0])
        for bad in (float("inf"), float("nan"), True, -1):
            with self.assertRaises(ValueError):
                B.observations(y, y, bad)


if __name__ == "__main__":
    unittest.main()
