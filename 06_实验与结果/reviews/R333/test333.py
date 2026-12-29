"""Synthetic-only tests. No private input or prediction is required."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry333 as g
import score333 as cli


@contextmanager
def temporary():
    # Keep even synthetic I/O in the caller's ignored worktree-local scratch.
    root = HERE.parents[2] / "local/R333"
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as name:
        yield Path(name)


def scene(w=10, h=1, fb=4., ref=2., original=None, q=None, tt=None, left=None, right=None,
          vl=None, vr=None, region=None):
    shape = (h, w)

    def grid(x, default, typ=float):
        return np.array(np.broadcast_to(default if x is None else x, shape), dtype=typ)

    return g.Scene(grid(left, .3), grid(right, .3), grid(vl, True, bool), grid(vr, True, bool),
                   grid(q, True, bool), grid(tt, True, bool), grid(ref, 2.),
                   fb/grid(ref, 2.), grid(original, fb/2.), {"pooled": grid(region, True, bool)}, fb)


def measure(s, z, alpha=None, mode="positive"):
    z = np.broadcast_to(np.asarray(z, dtype=float), s.q.shape).copy()
    a = np.ones_like(z) if alpha is None else np.broadcast_to(alpha, z.shape).copy()
    return g.evaluate(s, z, a, s.left)[mode]["depth"]["pooled"]


def sparse(s, pairs):
    z = np.full(s.q.shape, np.nan)
    for x, v in pairs:
        z[0, x] = v
    d, modes = g.validity(z, np.ones_like(z), s.fb)
    return g.warp(s, z, d, modes["positive"])


class Camera(unittest.TestCase):
    def test_crop_and_projection(self):
        u = np.array([800, 1574, 1000, 901], float)-g.X0
        v = np.array([480, 735, 700, 543], float)-g.Y0
        z = g.FB/np.array([400., 150., 100.25, 125.125])
        x, y, z = g.xyz(u, v, z)
        r, row = g.project_r(x, y, z)
        np.testing.assert_allclose(r, u-g.FB/z, rtol=0, atol=4e-13)
        np.testing.assert_allclose(row, v, rtol=0, atol=4e-13)
        self.assertAlmostEqual(r[0], 74.)
        self.assertEqual(g.K_FULL[0, 2], 966.2096481323242)
        self.assertAlmostEqual(g.FB, 625.3173359402946)
        self.assertTrue((np.sqrt(x*x+y*y+z*z) > z).all())

    def test_fixed_sites_and_edges(self):
        bands = g.bands()
        m = bands["pooled"]
        self.assertEqual(m.shape, (385, 1281))
        self.assertEqual(int(m.sum()), 99200)
        self.assertFalse((bands["480"] & bands["672"]).any())
        self.assertEqual(int((m[:, :-4] & m[:, 4:]).sum()), 98688)
        for y in (480, 543, 672, 735):
            for x in (800, 1574):
                self.assertTrue(m[y-408, x-326])
        for y, x in ((479, 800), (544, 800), (671, 800), (736, 800), (500, 799), (500, 1575)):
            self.assertFalse(m[y-408, x-326])

    def test_exact_integer_and_outside(self):
        s = scene(w=4, fb=1, vr=[1, 0, 1, 1], right=[.25, .5, 1, 0])
        state, valid, sample, _, _ = sparse(s, [(1, 1.)])
        self.assertEqual(state[0, 1], 4)
        self.assertTrue(valid[0, 1])
        self.assertEqual(sample[0, 1], .25)
        self.assertEqual(sparse(s, [(1, .8)])[0][0, 1], 1)  # -0.25 cannot wrap or clip.
        self.assertFalse(sparse(s, [(1, 2.)])[1][0, 1])  # 0.5 needs both taps.

    def test_hidden_even_when_occluder_outside_main(self):
        s = scene(w=6, fb=4, q=[1, 1, 1, 1, 1, 0], region=[0, 0, 0, 1, 0, 0],
                  left=[0, 0, 0, .8, 0, .2])
        state, _, _, dest, image = sparse(s, [(3, 2.), (5, 1.)])
        self.assertEqual((state[0, 3], state[0, 5]), (2, 4))
        self.assertTrue(dest[0, 1])
        self.assertAlmostEqual(image[0, 1], .2)
        out = g.evaluate(s, np.array([[0., 0., 0., 2., 0., 1.]]),
                         np.ones_like(s.z), s.left)
        self.assertEqual(out["positive"]["photo"]["main"]["states"]["hidden"], 1)
        self.assertEqual(out["positive"]["depth"]["pooled"]["main"]["answered"], 1)

    def test_partial_front(self):
        s = scene(w=3, fb=1)
        state, support, _, _, _ = sparse(s, [(1, 2.), (2, 1.)])
        self.assertEqual(state.tolist(), [[0, 3, 4]])
        self.assertTrue(support[0, 1])

    def test_equal_depth_tie_and_bad_left(self):
        s = scene(w=3, fb=1, left=[.8, 0, 1])
        state, _, _, dest, image = sparse(s, [(1, 2.), (2, 2.)])
        self.assertEqual(state.tolist(), [[0, 4, 4]])
        self.assertEqual(dest.tolist(), [[True, True, True]])
        np.testing.assert_allclose(image, [[0, .5, 1]])
        s.vl[0, 1] = False
        self.assertFalse(sparse(s, [(1, 2.), (2, 2.)])[3][0, 1])

    def test_scalar_visibility_oracle(self):
        # Independent enumeration of each target's candidate rays. The depths
        # give exact dyadic shifts, including ties and the right support border.
        rng = np.random.default_rng(333)
        for _ in range(20):
            h, w = 4, 12
            s = scene(w=w, h=h, fb=4., left=rng.random((h, w)), right=rng.random((h, w)),
                      vl=rng.random((h, w)) > .1, vr=rng.random((h, w)) > .2)
            z = rng.choice([0., 1., 2., 4., 8., 16.], size=(h, w))
            d = g.disparity(z, s.fb)
            state, support, sample, dest, image = g.warp(s, z, d, z > 0)
            for y in range(h):
                rays = {}
                for x in range(w):
                    if z[y, x] == 0:
                        continue
                    u = x-s.fb/z[y, x]
                    if 0 <= u <= w-1:
                        rays[x] = {t: 1.-abs(u-t) for t in range(w) if abs(u-t) < 1}
                wins = {x: 0 for x in rays}
                for t in range(w):
                    sources = [x for x in rays if t in rays[x]]
                    if not sources:
                        self.assertFalse(dest[y, t])
                        continue
                    depth = min(z[y, x] for x in sources)
                    near = [x for x in sources if z[y, x] == depth]
                    for x in near:
                        wins[x] += 1
                    defined = all(s.vl[y, x] for x in near)
                    self.assertEqual(dest[y, t], defined)
                    if defined:
                        expected = sum(rays[x][t]*s.left[y, x] for x in near)/sum(
                            rays[x][t] for x in near)
                        self.assertAlmostEqual(image[y, t], expected)
                for x in range(w):
                    if x not in rays:
                        self.assertEqual(state[y, x], int(z[y, x] > 0))
                        self.assertFalse(support[y, x])
                        continue
                    front = 4 if wins[x] == len(rays[x]) else 3 if wins[x] else 2
                    self.assertEqual(state[y, x], front)
                    ok = all(s.vr[y, t] for t in rays[x])
                    self.assertEqual(support[y, x], ok)
                    if ok:
                        expected = sum(s.right[y, t]*v for t, v in rays[x].items())
                        self.assertAlmostEqual(sample[y, x], expected)

    def test_no_visible_source(self):
        s = scene()
        state, valid, _, dest, _ = sparse(s, [])
        self.assertFalse((state | valid | dest).any())
        out = g.evaluate(s, np.zeros_like(s.z), np.ones_like(s.z), s.left)
        self.assertEqual(out["positive"]["photo"]["right_proxy"]["capped"], 1.)


class Loss(unittest.TestCase):
    def test_abstention_cannot_win(self):
        s = scene(w=2)
        first = measure(s, [2., 4.])
        second = measure(s, [2., np.nan])
        a, b = first["main"], second["main"]
        self.assertEqual((a["conditional_mae_mm"], b["conditional_mae_mm"]), (1000., 0.))
        self.assertEqual((a["capped_mm"], b["capped_mm"]), (500., 500.))
        self.assertEqual((a["fail_rate"], b["fail_rate"]), (.5, .5))
        self.assertIsNone(b["complete_mae_mm"])
        self.assertIs(second["by_start"]["fine"]["mean_protected"], False)

    def test_rejection_exhaustive(self):
        s = scene(w=8)
        z = np.array([[2., 3., 4., 1., 2.1, 4., 3.99, 1.]])
        d = g.disparity(z, s.fb)
        baseline = g.geometry(s, z, d, np.ones_like(z, dtype=bool), s.q)
        for code in range(256):
            v = (np.arange(8)[None, :]*0+code) & (1 << np.arange(8))
            res = g.geometry(s, z, d, v.astype(bool), s.q)
            for orig, masked in ((baseline["main"], res["main"]),
                                 (baseline["x4"]["main"], res["x4"]["main"])):
                self.assertGreaterEqual(masked["capped_mm"], orig["capped_mm"])
                self.assertGreaterEqual(masked["fail"], orig["fail"])

    def test_half_and_invalid_alpha(self):
        s = scene(w=8)
        alpha = [0., np.nextafter(.5, 0.), .5, 1., np.nan, 1.1, -.01, np.inf]
        a = g.evaluate(s, s.z, np.array([alpha]), s.left)
        self.assertEqual(a["positive"]["depth"]["pooled"]["main"]["answered"], 3)
        self.assertEqual(a["half"]["depth"]["pooled"]["main"]["answered"], 2)
        info = a["availability"]["main"]
        self.assertEqual((info["alpha_invalid"], info["alpha_zero"], info["alpha_weak"]),
                         (4, 1, 1))
        self.assertEqual(info["positive_z"], 8)

    def test_empty_domain_and_extremes(self):
        s = scene(w=6)
        a = g.evaluate(s, np.array([[np.inf, -1., 0., np.nan, 1e-320, 1e308]]),
                       np.ones_like(s.z), s.left)
        out = a["positive"]["depth"]["pooled"]
        self.assertEqual(out["main"]["answered"], 1)
        self.assertEqual(out["main"]["fail"], 6)
        self.assertIsNone(out["main"]["conditional_mae_mm"])
        self.assertTrue(out["main"]["mm_overflow"])
        self.assertIsNone(out["outside"]["coverage"])
        self.assertIsNone(out["outside"]["capped_mm"])
        json.dumps(a, allow_nan=False)

    def test_support_partition_and_fine_equality(self):
        # fb=6, ref=2 => disparity 3. Original z=3 has both errors exactly 1.
        s = scene(w=6, fb=6, original=[2., 6., 1., np.nan, 3., 3.],
                  tt=[1, 1, 1, 1, 0, 1], q=[1, 1, 1, 1, 1, 0])
        out = measure(s, [3, 1, 2, 2, 2, 2])
        self.assertEqual([out[k]["n"] for k in ("q", "q_s", "tt", "outside", "main")],
                         [5, 4, 4, 1, 3])
        self.assertEqual([out["by_start"][k]["n"] for k in ("fine", "middle", "coarse")],
                         [1, 1, 1])
        self.assertEqual(out["main"]["gt1_answered"], 0)
        self.assertIs(out["by_start"]["fine"]["mean_protected"], True)
        self.assertEqual(out["by_start"]["coarse"]["fine_hits"], 1)

    def test_small_fine_damage(self):
        s = scene(w=3)
        out = measure(s, 2.001)
        self.assertEqual(out["by_start"]["fine"]["fine_hits"], 3)
        self.assertIs(out["by_start"]["fine"]["mean_protected"], False)

    def test_edge_bias_and_missing(self):
        s = scene(w=5, h=2)
        out = measure(s, 4.)
        self.assertEqual(out["main"]["fail"], 10)
        self.assertEqual(out["x4"]["fine"]["n"], 2)
        self.assertEqual(out["x4"]["fine"]["capped_mm"], 0.)
        z = np.array([[0., 2., 2., 2., 4.], [4., 2., 2., 2., 2.]])
        out = measure(s, z)["x4"]["main"]
        self.assertEqual((out["n"], out["missing"], out["fail"]), (2, 1, 2))
        self.assertEqual(out["capped_mm"], 1000.)
        self.assertEqual(out["conditional_mae_mm"], 2000.)

    def test_left_grey_cannot_change_geometry(self):
        s = scene(w=6)
        pic = np.array([[np.nan, .3, 3., .3, .3, .3]])
        a = g.evaluate(s, s.z, np.ones_like(s.z), pic)
        self.assertEqual(a["positive"]["depth"]["pooled"]["main"]["fail"], 0)
        self.assertEqual(a["left_fit"]["crop"]["missing"], 1)
        self.assertEqual(a["left_fit"]["out_of_unit"], 1)
        self.assertAlmostEqual(a["left_fit"]["crop"]["capped"], 2/6)

    def test_sgbm_not_a_render(self):
        s = scene(w=5, original=[np.nan, 2., 2., 2., 2.])
        result = g.evaluate(s)
        self.assertNotIn("half", result)
        self.assertNotIn("alpha_half", result["availability"]["crop"])
        self.assertNotIn("left_fit", result)
        self.assertEqual(result["original"]["depth"]["pooled"]["outside"]["missing"], 1)


def fake_scene():
    """A full-size artificial test fixture. No files or labels read."""
    height, width = g.FULL
    x = np.arange(width, dtype=np.uint16)
    pair = dict(left=np.broadcast_to(x, (height, width)),
                right=np.broadcast_to(x+100, (height, width)),
                valid_left=np.ones(g.FULL, dtype=bool), valid_right=np.ones(g.FULL, dtype=bool),
                K=g.K_FULL.copy(), baseline_m=np.array(g.B))
    prior = {"disparity_px": np.full(g.FULL, 100, dtype=np.float32)}
    # Three left-only locations deliberately have no SGBM.
    prior["disparity_px"][480, 800:803] = np.nan
    reference = dict(depth_m=np.full(g.FULL, g.FB/100.),
                     disparity_px=np.full(g.FULL, 100.), q=np.ones(g.FULL, dtype=bool))
    return cli.assemble(pair, prior, reference, np.ones(g.FULL, bool))


class Interface(unittest.TestCase):
    def test_parse_and_reject(self):
        self.assertEqual(cli.parse_methods(["ours=folder/a=b.npz"])["ours"].name, "a=b.npz")
        for fields in ([], ["x"], ["X="], ["SGbm=a"], ["x=a", "x=b"], ["bad/name=a"]):
            with self.assertRaises(ValueError):
                cli.parse_methods(fields)

    def test_bad_archives(self):
        with temporary() as root:
            p = root/"fake.npz"
            a = np.zeros(g.SHAPE, np.float32)
            np.savez(p, z=a, image=a)
            with self.assertRaises(ValueError):
                cli.prediction(p, cli.sha(p))
            np.savez(p, z=a.T, alpha=a, image=a)
            with self.assertRaises(ValueError):
                cli.prediction(p, cli.sha(p))
            np.savez(p, z=a, alpha=a, image=a, unused=np.array([None], dtype=object))
            ok = cli.prediction(p, cli.sha(p))
            self.assertEqual(set(ok.keys()), {"z", "alpha", "image"})
            with self.assertRaises(ValueError):
                cli.prediction(p, "f"*64)

    def test_bad_seal_stops_before_truth(self):
        with temporary() as root, patch.object(cli, "load_scene") as mock:
            p = root/"empty.npz"
            np.savez(p, image=np.array([0]))
            with self.assertRaises(ValueError):
                cli.batch(root, {"x": p}, {"x": "0"*64})
            with self.assertRaises(ValueError):
                cli.batch(root, {"x": p}, {"x": cli.sha(p)})
            with self.assertRaises(ValueError):
                cli.batch(root, {"x": p}, {"x": cli.sha(p), "y": "0"*64})
            mock.assert_not_called()

    def test_invalid_reference_and_shapes(self):
        a = scene()
        a.d[0, 0] += .01
        with self.assertRaises(ValueError):
            a.__post_init__()
        a = scene()
        with self.assertRaises(ValueError):
            g.evaluate(a, a.z.T, np.ones_like(a.z), a.left)

    def test_full_size_synthetic_cli(self):
        s = fake_scene()
        self.assertAlmostEqual(s.left[0, 0], np.sqrt(326/4095))
        self.assertEqual(s.q.shape, g.SHAPE)
        with temporary() as tmp, patch.object(cli, "load_scene", return_value=s):
            result, a, b, seal = (tmp/k for k in ("check.json", "first.npz", "second.npz",
                                                   "seal.json"))
            np.savez(a, z=s.z, alpha=np.ones_like(s.z), image=s.left)
            np.savez(b, z=s.z+2., alpha=np.full(g.SHAPE, .25), image=s.left)
            # Reverse order, independent of filenames and ordering in seal.
            seal.write_text(json.dumps({"a": cli.sha(a), "b": cli.sha(b)}), "utf8")
            commands = ["--out", str(result), "--polar", str(tmp), "--hashes", str(seal),
                        "b="+str(b), "a="+str(a)]
            captured = io.StringIO()
            with redirect_stdout(captured):
                cli.main(commands)
            self.assertEqual(captured.getvalue(), "")
            text = result.read_text("utf8")
            self.assertNotIn(str(tmp), text)
            self.assertNotIn("NaN", text)
            with self.assertRaises(ValueError):
                cli.main(commands)
            whole = json.loads(text)
            self.assertTrue(whole["checked_external_seal"])
            output = whole["methods"]
            self.assertEqual(set(output), {"SGBM", "a", "b"})
            self.assertEqual(output["a"]["left_fit"]["crop"]["capped"], 0)
            main = output["a"]["positive"]["depth"]["pooled"]
            self.assertEqual(main["main"]["n"], 99197)
            self.assertEqual(main["main"]["complete_mae_mm"], 0)
            self.assertEqual(main["outside"]["answered"], 3)
            self.assertEqual(main["x4"]["main"]["n"], 98685)
            self.assertLess(output["a"]["positive"]["photo"]["main"]["projected"]["capped"],
                            1e-12)
            m = output["b"]["positive"]["depth"]["pooled"]["main"]
            self.assertEqual((m["fail"], m["missing"]), (99197, 0))
            lower = output["b"]["half"]["depth"]["pooled"]["main"]
            self.assertEqual((lower["fail"], lower["missing"]), (99197, 99197))
            solo = cli.batch(tmp, {"a": a})["methods"]
            self.assertEqual(output["a"], solo["a"])
            self.assertEqual(output["SGBM"], solo["SGBM"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
