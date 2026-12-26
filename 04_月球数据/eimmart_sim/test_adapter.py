"""Public manifests + in-memory replacement only. Neither orbit code nor CSPICE is imported."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eimmart_sim import camera, release20, simulate, windows, recipes


class SyntheticPair(dict):
    pass


class Pool:
    def __init__(self, n=0):
        self.n = n
        self.log = []

    def ktotal(self, key):
        if key != "ALL":
            raise ValueError("unexpected pool query")
        self.log.append(self.n)
        return self.n


class Adapter(unittest.TestCase):
    def setUp(self):
        self.sp = Pool()
        self.constructor = object()
        self.cams = SyntheticPair()
        for pid in simulate.PIDS:
            self.cams[pid] = NS(pid=pid, pitch=-.007, bore=2496., f=701.57, k=1.83e-5, ns=5064,
                                nl=52224, span=(24, 5024))
        self.cams.model = NS(sp=self.sp)
        self.cams.coverage = {}
        self.cams.solution, self.cams.timing = "grail", "pds3"
        self.cams.bus, self.cams.head, self.cams.engine = "v02", "v07", "cspice"
        self.loaded, self.exit_n = 12, 0
        self.rt = NS(construct=self.constructor, pair=self.pair)  # no rt.Cameras attribute

    @contextmanager
    def pair(self, **opts):
        self.assertEqual(opts, dict(solution="grail", timing="pds3", bus="v02",
                                    head="v07", engine="cspice"))
        self.sp.n = self.loaded
        try:
            yield self.cams
        finally:
            self.sp.n = self.exit_n

    def checked(self):
        def validate(rt, cams):
            simulate._validate(rt, cams, SyntheticPair, self.constructor)
        return camera.checked_pair(self.rt, self.sp, validate)

    def test_public_data(self):
        table = (camera.ORBIT/"inputs.csv").read_bytes()
        labels, kernels = camera.selected(table)
        self.assertEqual((len(labels), len(kernels)), (4, 12))
        with self.assertRaisesRegex(ValueError, "changed"):
            camera.selected(table.replace(b"_v07.bc", b"_v06.bc"))
        spans = release20.station_table(release20.WINDOWS.read_bytes(), camera.WINDOWS_SHA)
        pool = recipes.eligible(spans)
        self.assertEqual(len(pool), 308)
        self.assertEqual(spans["9686-279-3"], [[-11000, 11000]])
        self.assertEqual(windows.coverage(spans), [(38, 10), (54, 9), (54, 10), (63, 11), (71, 10)])

    def test_empty_to_12_to_empty(self):
        with self.checked() as cams:
            self.assertIs(cams, self.cams)
        self.assertEqual(self.sp.log, [0, 12, 12, 0])

    def test_wrong_runtime(self):
        for attr, value in (("solution", "regular"), ("engine", "direct"), ("head", "v06"),
                            ("timing", "xml"), ("bus", "v01")):
            old = getattr(self.cams, attr)
            setattr(self.cams, attr, value)
            with self.assertRaisesRegex(ValueError, "E020 requires"), self.checked():
                self.fail("non-primary runtime reached")
            self.assertEqual(self.sp.n, 0)
            setattr(self.cams, attr, old)
        self.rt.construct = object()
        with self.assertRaisesRegex(ValueError, "E020 requires"), self.checked():
            self.fail("wrong constructor")

    def test_nonempty_and_wrong_load(self):
        self.sp.n = 1
        with self.assertRaisesRegex(ValueError, "initial"), self.checked():
            self.fail("preexisting pool")
        self.assertEqual(self.sp.n, 1)  # never clear another owner's pool
        self.sp.n, self.loaded = 0, 11
        with self.assertRaisesRegex(ValueError, "loaded"), self.checked():
            self.fail("missing kernel")
        self.assertEqual(self.sp.n, 0)

    def test_interruption_and_leaks(self):
        with self.assertRaises(InterruptedError), self.checked():
            raise InterruptedError("artificial interruption")
        self.assertEqual(self.sp.n, 0)
        with self.assertRaisesRegex(ValueError, "changed during"), self.checked():
            self.sp.n = 13
        self.assertEqual(self.sp.n, 0)
        self.exit_n = 1
        with self.assertRaisesRegex(ValueError, "not cleared"), self.checked():
            pass
        self.assertEqual(self.sp.n, 1)

    def tearDown(self):
        self.assertNotIn("spiceypy", sys.modules)
        self.assertNotIn("eimmart_orbit.runtime", sys.modules)


if __name__ == "__main__":
    unittest.main()
