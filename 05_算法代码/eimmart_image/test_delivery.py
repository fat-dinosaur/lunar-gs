"""Offline synthetic tests. No imagery, measured elevations, gate or camera context."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import predict_track as runner
import numpy as np

import contract as c
import delivery
import observables as obs
import verify_public as public
from beam_shift import frame_offsets


@contextmanager
def scratch():
    with tempfile.TemporaryDirectory(dir=c.HERE) as tmp:
        yield Path(tmp)


def blank_result():
    mode = dict(n_heights=0, n_evaluated=0, status="no_overlap", refined=[], coarse=[])
    return dict(status="no_overlap", chosen=None, modes=dict(intensity=mode, balanced=mode),
                sparse=dict(status="insufficient_valid_pixels", height_m=None, row_bias_px=None,
                            diagnostics={}, comparison="unavailable", bias_px=None, support=0))


def blank_sensor():
    info = {pid: dict(sample=2500., line=1000., inside=True, reason="ok") for pid in c.PIDS}
    return dict(zero_height=info, line0=[800, 800], actual_line0=[800, 800],
                finite=[0, 0], strip_sha256=["2"*64, "3"*64])


def mock_ok():
    shape = (obs.N, obs.N)
    maps = {k: np.ones(shape, bool) if k in delivery.BOOL else np.zeros(shape)
            for k in delivery.MAPS}
    maps.update(slopes=np.zeros((2, obs.N, obs.N, 2)), plane_offset_es=np.zeros(3),
                images=np.zeros((2, obs.N, obs.N)))
    peak = dict(height_m=0., bias_px=0., score=.75)
    counts = {k: obs.N**2 for k in ("fixed", "common", "stereo", *delivery.UPDATES)}
    counts.update({k+"_inside": obs.N**2 for k in c.METHODS[1:6]})
    result = dict(status="ok", chosen=peak, modes=dict(balanced=dict(refined=[peak])),
                  counts=counts, sparse=dict(status="unavailable"))
    return result, maps


class Contracts(unittest.TestCase):
    def test_catalog(self):
        sites = obs.positions()
        self.assertEqual(len(sites), 364)
        self.assertEqual(sum(p["frames"] for p in sites), 883)
        self.assertEqual(sum(len(p["point_keys"]) for p in sites), 3374)
        self.assertEqual(sum(p["same_edges"] for p in sites), 5648)
        self.assertEqual(len({p["orbit"] for p in sites}), 13)
        self.assertEqual(sites[0]["point_keys"], [f'1168/{i}/{j}' for i in (543, 544, 545)
                                                   for j in range(1, 6) if (i, j) != (545, 4)])
        self.assertEqual(sites[-1]["site"], "9686-534-3")

    def test_e020_bindings(self):
        self.assertEqual(c.SCHEMA, "E020.image-only.1")
        self.assertEqual(c.ARTIFICIAL, "E020.double-right.synthetic.1")
        self.assertEqual(c.PIDS, ("M1098408548RC", "M1098422839RC"))
        self.assertEqual((c.TRACKS, c.COUNT, c.BEAMS, c.FRAMES, c.SAME, c.CROSS),
                         (13, 364, 3374, 883, 5648, 8179))
        self.assertEqual(c.METHODS, ("plane", "stereo", "prior", "gs", "inverse", "joint",
                                     "traditional", "p_direct", "p_gs", "p_inverse"))
        self.assertEqual(c.MASKS, ("common", "fixed", "common6"))
        self.assertEqual(c.SIZES, dict(common=10, fixed=10, common6=6))
        self.assertEqual(runner.STAGE.name, "eimmart_stage")
        self.assertEqual(public.REGION, "04_月球数据/eimmart_region/")
        b = c.binding(obs.positions()[0], "a"*64)
        self.assertEqual((b["shape"], b["step_m"], b["diameter_m"]), ([129, 129], 1.5, 5.))
        self.assertEqual((b["axes"], b["pressure_radii_m"]), (["south", "east"], [3, 6]))
        self.assertEqual(b["pressure_axis_m"], obs.AXIS.tolist())
        self.assertEqual(b["pids"], list(c.PIDS))
        self.assertEqual(len([e for e in obs._rows("edges") if e["kind"] == "cross"]), 8179)

    def test_native_limits(self):
        for sample, line0 in ((23.5, 0), (5023.499, 51824)):
            x = blank_sensor()
            x["line0"] = x["actual_line0"] = [line0, line0]
            x["finite"] = [400*5000, 0]
            for p in x["zero_height"].values():
                p.update(sample=sample, line=line0+200)
            runner.validate_sensor(x)
        for sample in (23.499, 5023.5):
            x = blank_sensor()
            x["zero_height"][c.PIDS[0]]["sample"] = sample
            with self.assertRaisesRegex(ValueError, "native strip"):
                runner.validate_sensor(x)
        for key, value in (("finite", [2000001, 0]), ("actual_line0", [801, 800]),
                           ("strip_sha256", ["invalid", "b"*64]), ("zero_height", {})):
            with self.assertRaises(ValueError):
                runner.validate_sensor(dict(blank_sensor(), **{key: value}))

    def test_public_states(self):
        def beam(ten, six, fixed):
            return {name: dict(disc_full=value) for name, value in
                    (("common", ten), ("common6", six), ("fixed", fixed))}
        a = beam(True, True, True)
        self.assertEqual(public.state(False, [a]), "refused")
        for expected, other in zip(public.STATES[1:], (beam(False, False, False),
                                                       beam(False, False, True),
                                                       beam(False, True, True), a), strict=True):
            self.assertEqual(public.state(True, [a, other]), expected)
            self.assertEqual(public.state(True, [other, a]), expected)

    def test_public_bounds(self):
        site = obs.positions()[0]
        win = SimpleNamespace(site=site["site"], orbit=site["orbit"], lon_e_deg=site["lon_E"],
                              lat_n_deg=site["lat_N"], stable_64=True, interpolated="checked",
                              windows_64_m=((-800., 50.), (1200., 1400.)))
        self.assertEqual(runner.approved_bounds(site, win), [[-800., 50.], [1200., 1400.]])
        win.windows_64_m = ()
        self.assertEqual(runner.approved_bounds(site, win), [])
        with self.assertRaises(ValueError):
            runner.approved_bounds(obs.positions()[1], win)
        win.stable_64 = False
        with self.assertRaises(ValueError):
            runner.approved_bounds(site, win)

    def test_assignments_and_resume(self):
        for count in (1, 2, 3, 7, 364):
            all_ids = [k for w in range(count) for k in runner.assigned(w, count)]
            self.assertEqual(sorted(all_ids), list(range(364)))
        for w, n in ((-1, 3), (0, 0), (2, 2), (0, 365)):
            with self.assertRaises(ValueError):
                runner.assigned(w, n)
        with scratch() as base:
            path = base/"record"
            c.write(base/"record.part", b"pre")
            delivery.persist(path, b"prefix")
            delivery.persist(path, b"prefix")
            self.assertEqual(path.read_bytes(), b"prefix")
            with self.assertRaises(ValueError):
                delivery.persist(path, b"other")
            c.write(base/"other.part", b"bad")
            with self.assertRaises(ValueError):
                delivery.persist(base/"other", b"mismatch")

    def test_whitelist_and_no_network(self):
        for item in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
            with self.assertRaises(RuntimeError):
                runner.offline(item, ())
        with scratch() as path:
            (path/"unknown").touch()
            with self.assertRaises(ValueError):
                runner.check_out(path, complete=False)
            with patch.object(Path, "is_junction", return_value=True):
                with self.assertRaises(ValueError):
                    c.clean(path)


class Pressure(unittest.TestCase):
    def test_reference_operator(self):
        site = obs.positions()[0]
        frames = obs.layout(site["site"])
        grid = frames[0][2].grid
        e, s = grid.es()
        surface = np.stack([10.+j+.03*e+.04*j*s+.15*np.sin(e*.9+j) for j in range(10)])
        maps = dict(zip(c.METHODS, surface), common=obs.FULL, fixed=obs.FULL, common6=obs.FULL)
        public, table = obs.summarize(site, maps)
        self.assertTrue(table["full"].all())
        self.assertEqual(table["disc_m"].shape, (len(site["point_keys"]), 10, 17, 17))
        for keys, pairs, plan in frames:
            for radius, sl in [("3", slice(4, 13)), ("6", slice(0, 17))]:
                ref = frame_offsets(grid, surface, obs.FULL, plan.p, 5., plan.ij, obs.AXIS[sl])
                for q, (a, b, *_) in enumerate(pairs):
                    i, j = [site["point_keys"].index(k) for k in (a, b)]
                    delta = table["disc_m"][j, :, sl, sl]-table["disc_m"][i, :, sl, sl]
                    np.testing.assert_allclose(delta, ref["pred_m"][q], rtol=0., atol=1.e-9)
                    for field in ("interpolation_m", "numerical_m"):
                        vals = [np.asarray(public["spots"][x]["pressure"][radius][field])
                                for x in (i, j)]
                        np.testing.assert_allclose(vals[0]+vals[1], ref[field][q], rtol=0., atol=1.e-12)

    def test_independent_domains(self):
        z = np.ones((10, 129, 129))
        p = np.zeros(2)
        mask = obs.FULL.copy()
        mask[64, 70] = False
        a, values, valid = obs.pressure(p, z, mask,
                                        dict(disc_full=True, disc_m=[1.]*10, clearance_m=7.5))
        self.assertTrue(a["3"]["circle_full"] and a["3"]["box_full"])
        self.assertFalse(a["6"]["circle_full"] or a["6"]["box_full"])
        self.assertTrue(np.isnan(values[:, ~valid]).all())
        self.assertEqual(a["3"]["nodes_full"], 81)
        mask = obs.FULL.copy()
        mask[70, 70] = False
        a, _, _ = obs.pressure(p, z, mask, dict(disc_full=True, disc_m=[1.]*10,
                                                 clearance_m=7.5*np.sqrt(2.)))
        self.assertTrue(a["6"]["circle_full"])
        self.assertFalse(a["6"]["box_full"])
        self.assertIsNone(a["6"]["numerical_m"])

    def test_disk_tangency_point_and_domain_loss(self):
        # Nearest invalid square starts at x=3. Disk centered at 0.5 m is tangent.
        mask = obs.FULL.copy()
        mask[64, 67] = False
        plan = obs.BeamPlan(obs.Grid(129, 0., 0., 1.5), [[.5, 0.], [.49999, 0.]],
                            5., divisions=1, overlay=False)
        z = np.ones((10, 129, 129))
        tangent, inside = obs.nominal(plan, z, mask)
        self.assertTrue(tangent["point_full"])
        self.assertFalse(tangent["disc_full"])
        self.assertEqual(tangent["disc_m"], [None]*10)
        self.assertTrue(inside["disc_full"])
        self.assertFalse(obs.node_validity(plan.p[0], mask)[8, 8])
        self.assertTrue(obs.node_validity(plan.p[1], mask)[8, 8])

        site = obs.positions()[0]
        maps = dict(zip(c.METHODS, z), fixed=obs.FULL, common6=obs.FULL, common=obs.EMPTY)
        summary, table = obs.summarize(site, maps)
        self.assertFalse(table["full"].any())
        self.assertTrue(np.isnan(table["disc_m"]).all())
        for spot in summary["spots"]:
            self.assertTrue(spot["common6"]["disc_full"] and spot["fixed"]["disc_full"])
            self.assertEqual(len(spot["common6"]["disc_m"]), 6)
            self.assertEqual(len(spot["fixed"]["disc_m"]), 10)
            self.assertFalse(spot["common"]["disc_full"])
        self.assertEqual(public.state(True, summary["spots"]), "lost_at_ten")


class Issuance(unittest.TestCase):
    def test_premature_seal_does_not_block_resume(self):
        sites = obs.positions()[:1]
        with scratch() as out, patch.object(c, "KEYS", ("001",)):
            (out/"001").mkdir()
            (out/"001/maps.npz.part").write_bytes(b"partial")
            job = {"schema": "SYNTHETIC-INTERRUPTION"}
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                runner.issue(out, job, c.sha(c.encode(job)), sites)
            self.assertFalse((out/"sealed").exists())
            runner.check_out(out, complete=False)

    def test_audit_ten_grids(self):
        result, maps = mock_ok()
        del maps["images"]
        delivery.audit(result, maps)
        for key in ("common", "common6", "fixed", "p_direct_inside", "gs_valid"):
            maps[key][64, 64] = False
            with self.assertRaises(ValueError, msg=key):
                delivery.audit(result, maps)
            maps[key][64, 64] = True
        maps["p_gs"][64, 64] = 2.6
        with self.assertRaisesRegex(ValueError, "trust region"):
            delivery.audit(result, maps)
        maps["p_gs"][64, 64] = 0.
        result["chosen"] = dict(height_m=7.)
        with self.assertRaisesRegex(ValueError, "substitute peak"):
            delivery.audit(result, maps)

    def test_resume_and_verify(self):
        site = obs.positions()[0]
        model, sensor = Mock(), Mock()
        model.solve_pair.return_value = mock_ok()
        model.independent_route.side_effect = lambda *args, **kwargs: args[-1]
        sensor.describe.return_value = blank_sensor()
        with scratch() as out:
            args = (out, site, [[-50., 100.]], "1"*64, None, model, sensor, None)
            self.assertEqual(runner.predict_one(*args), "saved")
            self.assertEqual(model.independent_route.call_args.kwargs["bounds"], args[2])
            self.assertEqual(runner.predict_one(*args), "verified")
            model.solve_pair.assert_called_once()
            model.independent_route.assert_called_once()
            directory = out/"001"
            r, raw = delivery.read_case(directory, c.binding(site, "1"*64))
            self.assertNotIn("images", r["files"]["maps.npz"]["arrays"])
            self.assertTrue(public.pressure(out, r)["full"].all())
            with self.assertRaisesRegex(ValueError, "wrong station binding"):
                delivery.read_case(directory, c.binding(site, "9"*64))
            sensor.describe.return_value = dict(blank_sensor(), finite=[1, 0])
            with self.assertRaisesRegex(ValueError, "strip identity"):
                runner.predict_one(*args)
            changed = json.loads(raw)
            changed["spots"][0]["common"]["disc_m"][0] += .1
            (directory/"receipt.json").write_bytes(c.encode(changed))
            with self.assertRaisesRegex(ValueError, "incorrect beam summary"):
                delivery.read_case(directory, c.binding(site, "1"*64))

    def test_full_blank_inventory(self):
        with scratch() as out:
            sites = obs.positions()
            sources = {public.REGION+k: c.file_digest(c.ROOT/public.REGION/k)
                       for k in public.HORIZONTAL}
            job = dict(schema="E020-SYNTHETIC-ALL-REFUSALS", prediction=sources)
            digest = c.sha(c.encode(job))
            for site in sites:
                delivery.save_case(out/site["key"], c.binding(site, digest),
                                   blank_sensor(), blank_result(), {})
            with self.assertRaises(ValueError):
                runner.issue(out, job, digest, sites[:-1])
            first = runner.issue(out, job, digest, sites)
            second = runner.issue(out, job, digest, sites)
            self.assertEqual(first, second)
            manifest, records = c.read_seal(out/"sealed", first)
            self.assertEqual(manifest["schema"], c.SCHEMA)
            self.assertEqual(manifest["job_sha256"], digest)
            bare = public.support(manifest, records)
            self.assertFalse(bare["pressure_checked"])
            with self.assertRaisesRegex(ValueError, "unbound geometry"):
                public.read_geometry(dict(prediction={k: "0"*64 for k in sources}))
            summary = public.support(manifest, records, out)
            self.assertEqual(dict(bare, pressure_checked=True), summary)
            self.assertEqual(len(summary["by_track"]), 13)
            self.assertTrue(all(row["same_original_weight"]["refused"] == 1/13
                                for row in summary["by_track"].values()))
            self.assertEqual(summary["all_tracks"]["same_original_weight"]["refused"], 1.)
            self.assertEqual(summary["all_tracks"]["spots"]["refused"], 3374)
            self.assertEqual(summary["all_tracks"]["same"]["refused"], 5648)
            self.assertEqual(len(records), c.COUNT)
            self.assertEqual(sum(len(r["spots"]) for r in records), c.BEAMS)
            self.assertEqual(sum(len(r["same_edges"]) for r in records), c.SAME)
            self.assertTrue(all(s[d]["disc_m"] == n*[None] for r in records
                                for s in r["spots"] for d, n in c.SIZES.items()))
            last = out/"364/pressure.npz"
            last.write_bytes(last.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                delivery.read_case(last.parent, c.binding(sites[-1], digest))
            with self.assertRaisesRegex(ValueError, "changed pressure"):
                public.pressure(out, records[-1])
            sealed = out/"sealed/364.json"
            sealed.write_bytes(sealed.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                c.read_seal(out/"sealed", first)


if __name__ == "__main__":
    sys.addaudithook(runner.offline)
    unittest.main()
