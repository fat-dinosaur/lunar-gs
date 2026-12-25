"""Offline development tests. No kernel opening, release read, held draw, or estimator."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from next_sim.simulate import CFG, Surface, PIDS, arrays, generate, directions, base, np, support
from next_sim.recipes import candidates, eligible, draw, load_cases
from next_sim.windows import audit, intervals
from next_sim.development import Fixture
from next_sim.handoff import inputs, METHODS


class TestGate(unittest.TestCase):
    def setUp(self):
        self.split, (self.dev,) = load_cases()
        self.surf = Surface(self.dev)

    def test_release_closed_before_io(self):
        self.assertEqual(self.split, "dev")
        with self.assertRaises(PermissionError):
            load_cases(object())
        with self.assertRaises(PermissionError):
            draw(None, None, None)
        with self.assertRaises(PermissionError):
            generate(None, "test", 1, None)
        self.dev["grade"][0] += 1
        with self.assertRaises(ValueError):
            arrays(None, self.dev)
        self.assertEqual(load_cases()[1][0]["grade"][0], .026)

    def test_longitude_and_truth(self):
        s = self.surf
        self.assertGreater(s.lon, 180)
        self.assertLess(s.lon0, 0)
        self.assertEqual(s.truth()["height_m"][64,64], self.dev["base_m"])
        for a,b in [(0.,0.), (-96.,96.), (96.,-96.), (6200.,-250.)]:
            p = base.world(*s.coords(a,b), s.height(a,b))
            f, _, x, y = s.residual(p)
            self.assertLess(max(abs(f),abs(x-a),abs(y-b)), 1e-7)

    def test_full_population(self):
        pop = candidates()
        self.assertEqual(len(pop),436)
        self.assertEqual(len({p["orbit"] for p in pop.values()}),16)
        d = lambda k: ((pop[k]["lon"]-196.916)*.927)**2 + (pop[k]["lat"]-22.05359)**2
        self.assertEqual(min(pop,key=d), self.dev["site"])
        spans = {s:[[-4301.,3451.]] for s in pop}
        self.assertEqual(len(eligible(spans)),436)
        for v in ([[-4300,3451]], [[-4301,3450]], [[-4400,0],[.1,3500]], []):
            spans[self.dev["site"]] = v
            with self.assertRaises(ValueError):
                eligible(spans)
        del spans[self.dev["site"]]
        with self.assertRaises(ValueError):
            eligible(spans)

    def test_coverage_without_drawing(self):
        # Ideal all-visible detector. Only tests census, not the actual admissible count.
        c = SimpleNamespace(span=(24,5024), nl=52224, project=lambda p:(2500.,20000.),
                            pose=lambda l:(base.world(196.9,22.05,135000.),None))
        spans, info = audit(dict.fromkeys(PIDS,c))
        self.assertEqual(len(spans),436)
        self.assertEqual(info["approved"],436)
        self.assertEqual(len(info["bands_excluding_dev_orbit"]),5)
        c.project = lambda p:(87.5,20000.)
        with self.assertRaises(ValueError):
            audit(dict.fromkeys(PIDS,c))
        two = intervals(list(range(-10,11)), lambda h: 2 < abs(h) < 6)
        self.assertEqual(len(two),2)
        self.assertTrue(all(2 < abs(a) < 6 for pair in two for a in pair))

    def test_detector_and_visibility(self):
        cams = Fixture(self.surf)
        c = cams[PIDS[0]]
        c.pitch = abs(c.pitch)
        with self.assertRaises(ValueError):
            directions(c)
        c.project = lambda p:(float("nan"),20000.)
        with self.assertRaises(ValueError):
            support(cams,self.surf,[20000,20000],self.surf.truth())
        s = self.surf
        p = base.world(s.lon,s.lat)[None,None,:]
        up = p/base.R
        with self.assertRaises(ValueError):
            base.radiance(p,up,-up,p-up*1e11,.1,s)

    def test_image_only(self):
        jp = SimpleNamespace(PIDS=PIDS, METHODS=METHODS, N=129, SPACING=1.5,
                             Strip=lambda a,b:(a,b))
        a = np.full((2,400,5064), np.nan, dtype=np.float32)
        a[:,:,24:5024] = .1
        img = dict(if_image=a,line0=np.array([0,51824],np.int32),pid=np.array(PIDS),
                   lon_E=np.array(self.surf.lon),lat_N=np.array(self.surf.lat))
        _,_,st = inputs(img,jp)
        self.assertEqual(st[1][1],51824)
        for bad in (dict(img, height_m=None),dict(img,pid=img["pid"][::-1]),
                    dict(img,line0=np.array([0,-1],np.int32))):
            with self.assertRaises(ValueError):
                inputs(bad,jp)
        a[0,5,5024] = 0.
        with self.assertRaises(ValueError):
            inputs(img,jp)


if __name__ == "__main__":
    unittest.main()
