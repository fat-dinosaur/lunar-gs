"""No real data or formal inputs. Test the seal boundary with anonymous dummy solutions."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from predict import bucket
import archive as a
from compare import compare, distance
import replay

import numpy as np
from identifiability import initial


@contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
        yield Path(tmp)


def dummy_solutions(angle):
    slots = a.order(angle)
    arrays = {k: np.zeros((len(slots), *shape), dtype=dtype)
              for k, (dtype, shape) in a.OUTPUTS.items()}
    arrays["valid"][:] = True
    arrays["gain"][:] = 1.
    arrays["height_m"] = np.stack([initial(a.N, a.GSD, k) for k, _, _ in slots])
    return arrays


def dummy_seal(base, *, delta=0.):
    settings = a.job("demo", "a"*64)
    pack = base/"sealed"
    records = []
    for i, key in enumerate(a.keys("demo")):
        angle = (0, 37, 90)[i % 3]
        identity = dict(angle_deg=angle, arrays={k: a.sha((str(angle)+k).encode()) for k in a.INPUTS})
        b = a.binding(settings, key, dict(file_sha256="b"*64, arrays=identity["arrays"]), identity)
        path = pack/"cases"/key
        path.mkdir(parents=True)
        arrays = dummy_solutions(angle)
        arrays["height_m"][0, 28, 28] += delta
        sig = a.store(path, b, arrays)
        records.append(a.load(path, settings, key, sig)[0])
    raw = a.encoded(a.manifest(settings, records))
    signature = a.persist(pack/"prediction.json", raw)
    pin = base/"commitment.sha256"
    a.persist(pin, signature.encode("ascii"))
    return pack, pin


class Forbidden:
    def __fspath__(self):
        raise AssertionError("release root touched before complete verification")


class Contract(unittest.TestCase):
    def test_method_order_and_workers(self):
        for mode in ("demo", "formal"):
            for workers in (1, 2, 3, 4):
                all_keys = [k for w in range(workers) for k in bucket(mode, w, workers)]
                self.assertEqual(sorted(all_keys), list(a.keys(mode)))
        for w, n in ((0, 0), (-1, 4), (2, 2), (4, 5)):
            with self.assertRaises(ValueError):
                bucket("demo", w, n)
        self.assertEqual(len(a.order(0)), 18)
        for angle in (37, 90):
            self.assertEqual(len(a.order(angle)), 12)
            self.assertTrue(all(p == .5 and method != "line" for _, method, p in a.order(angle)))
        self.assertEqual({f: n*96 for f, n in replay.TABLES_PER_SEED.items()},
                         dict(cases=32832, pairs=16416, signed_initial=10944, physical=864,
                              phase_cases=2304, phase_pairs=1152, phase_contrasts=576))

    def test_invalid_anonymous_input(self):
        with scratch() as base:
            (base/"private").mkdir()
            with self.assertRaisesRegex(ValueError, "inventory"):
                a.index(base, "demo", "f"*64, exported=True)
            with patch.object(Path, "is_junction", return_value=True):
                with self.assertRaisesRegex(ValueError, "linked"):
                    a.clean(base)
        for slope in (np.zeros((2, 2)), np.array([[.36, 0.], [-.36, 0.]])):
            with self.assertRaisesRegex(ValueError, "geometry"):
                a.orientation(slope)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            a.separate(a.HERE, a.HERE/"sub")
        with self.assertRaisesRegex(ValueError, "inventory"):
            a.member_arrays(a.pack(dummy_solutions(37)), a.INPUTS, 1_500_000)

    def test_asymmetric_mask_or_gain(self):
        for name in ("valid", "gain", "bias"):
            solutions = dummy_solutions(37)
            if name == "valid":
                solutions[name][1, 0, 0] = False
            else:
                solutions[name][1].flat[0] += .1
            with self.assertRaisesRegex(ValueError, "asymmetric"):
                a.audit(solutions, 37)
        solutions = dummy_solutions(0)
        solutions["height_m"][0, 12, 12] = 3.
        with self.assertRaisesRegex(ValueError, "support or update"):
            a.audit(solutions, 0)

    def test_repeat_input_and_resume(self):
        with scratch() as base:
            path = base/"receipt.json"
            (base/"receipt.json.part").write_bytes(b"ab")
            a.persist(path, b"abc")
            self.assertEqual(a.persist(path, b"abc"), a.sha(b"abc"))
            with self.assertRaises(ValueError):
                a.persist(path, b"abd")
            pack, pin = dummy_seal(base)
            header, records = a.verified(pack, "demo", a.commitment(pin))
            self.assertEqual(header["fits"], 252)
            records[-1]["solutions_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "identical input"):
                a.count_and_check(records, "demo")
            with self.assertRaisesRegex(ValueError, "order"):
                a.count_and_check(records[:-1], "demo")

    def test_bad_last_file_or_wrong_role_cannot_open(self):
        with scratch() as base:
            pack, pin = dummy_seal(base)
            with self.assertRaises(ValueError):
                replay.replay(pack, pin, Forbidden(), Forbidden(), demo=False)
            last = pack/"cases/0018/solutions.npz"
            before = last.read_bytes()
            last.write_bytes(before[:-1]+bytes([before[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.replay(pack, pin, Forbidden(), Forbidden(), demo=True)
            pin.write_bytes(b"0"*64)
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.replay(pack, pin, Forbidden(), Forbidden(), demo=True)
            pin.write_bytes(b"missing")
            with self.assertRaisesRegex(ValueError, "independent"):
                replay.replay(pack, pin, Forbidden(), Forbidden(), demo=True)

    def test_precise_and_numerical_checks_separate(self):
        with scratch() as base:
            p, left = dummy_seal(base/"a")
            q, right = dummy_seal(base/"b", delta=1.e-6)
            report = compare(p, left, q, right, demo=True)
            self.assertFalse(report["exact_prediction"])
            self.assertEqual(report["exact_solution_files"], 0)
            self.assertTrue(report["within_tolerance"])
            self.assertEqual(report["fields"]["height_m"]["max_abs"], 1.e-6)
        self.assertEqual(distance("valid", np.array([True]), np.array([False]))["outside"], 1)
        self.assertEqual(distance("fitted", np.array([0.]), np.array([1.e-5]))["outside"], 1)


if __name__ == "__main__":
    unittest.main()
