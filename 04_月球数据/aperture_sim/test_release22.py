"""No release entry, native cameras or real seeds. Files live only in a temporary local fixture."""
from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from aperture_sim import release22 as app, selection as sel, storage as db

FAKES = {"a": bytes(range(32)), "b": bytes(reversed(range(32)))}
PINS = {g: app.digest(s) for g, s in FAKES.items()}
BIND = dict(trial="synthetic", seed_sha256=PINS, freeze="a"*40, source_digest="b"*64,
            inherited_digest="c"*64, windows_sha256="d"*64)


def artificial():
    pool = {sel.DEV: dict(orbit=9686, lat=24.1)}
    for i, lo in enumerate(sel.BANDS[:-1]):
        for o in sel.ORBITS:
            pool[f"fake-{o}-{i}"] = dict(orbit=o, lat=lo+.05)
    return pool


class Design(unittest.TestCase):
    def test_public_counts_no_sample(self):
        original = sel.r.prior.draw
        with patch.object(sel.r.prior, "draw", side_effect=AssertionError("unexpected draw")):
            census = sel.feasibility(sel.population())
        self.assertIs(original, sel.r.prior.draw)
        self.assertEqual(census["windows_per_band"], [14, 24, 22, 27, 31])
        self.assertEqual((census["orbit_assignments"], census["a_window_sets"],
                          census["minimum_b_window_sets"], census["maximum_b_window_sets"]),
                         (102, 415752, 266520, 345611))
        self.assertNotIn("eimmart_orbit.runtime", sys.modules)
        self.assertNotIn("spiceypy", sys.modules)

    def test_identical_to_two_old_draws_on_fictitious_keys(self):
        pool = artificial()
        saved = deepcopy(sel.r.CFG)
        actual = sel._select(FAKES, PINS, pool)
        remaining = dict(pool)
        for g in ("a", "b"):
            # Reference only: inject fake horizontal rows into the original five-slot sampler.
            with patch.object(sel.r, "eligible", return_value=remaining):
                expected = app.base._select(FAKES[g], dict(seed_sha256=PINS[g]),
                                            dict.fromkeys(range(364)))
            self.assertEqual(actual[g], expected)
            orbits, bands = set(), set()
            for case in actual[g]:
                station = remaining.pop(case["site"])
                orbits.add(station["orbit"])
                bands.add(sum(station["lat"] >= edge for edge in sel.BANDS))
            self.assertEqual((len(orbits), bands), (5, {1, 2, 3, 4, 5}))
        self.assertEqual(sel._select(FAKES, PINS, dict(reversed(list(pool.items())))), actual)
        self.assertEqual(sel.r.CFG, saved)
        with self.assertRaises(PermissionError):
            sel.r.draw(None, None, None)

    def test_fail_closed(self):
        pool = artificial()
        with self.assertRaises(ValueError):
            sel._select(FAKES, PINS, dict(pool, bad=dict(orbit=7601, lat=24.1)))
        with self.assertRaises(ValueError):
            sel._select(FAKES, PINS, {k: v for k, v in pool.items() if v["lat"] > 23.81})
        for seeds, pins in (({"a": FAKES["a"]}, PINS), (dict(FAKES, b=FAKES["a"]), PINS),
                            (dict(FAKES, a=b"!"), dict(PINS, a=app.digest(b"!"))),
                            (FAKES, dict(PINS, a=PINS["b"], b=PINS["a"])),
                            (dict(FAKES, a=FAKES["b"]), dict(PINS, a=PINS["b"]))):
            with self.assertRaises(ValueError):
                sel._select(seeds, pins, pool)

    def test_required_flags_and_hashes(self):
        params = ["generate", "--images", "images", "--private", "vault", "--root", ".",
                  "--seed-a", "a", "--seed-b", "b", "--seed-a-sha", PINS["a"],
                  "--seed-b-sha", PINS["b"], "--windows-sha", app.base.camera.WINDOWS_SHA,
                  "--freeze-sha", "a"*40, "--confirm-release"]
        for flag in ("--seed-a-sha", "--seed-b-sha", "--freeze-sha", "--windows-sha",
                     "--confirm-release", "--seed-a", "--seed-b"):
            i = params.index(flag)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.parser().parse_args(params[:i]+params[i+2:])
        args = app.parser().parse_args(params)
        self.assertEqual(app.commitments(args), PINS)
        for key, value in (("windows_sha", "0"*64), ("seed_b_sha", PINS["a"]), ("seed_a_sha", "x")):
            with self.assertRaises(ValueError):
                app.commitments(NS(**dict(vars(args), **{key: value})))
        with self.assertRaises(ValueError):
            app._paths(NS(**dict(vars(args), seed_b=Path("images/b"))))

    def test_owner_freeze_and_commitment_binding(self):
        # c748176 lacks the new arm; this probe exercises the actual inherited source
        # inventory, using a stand-in for the still separate integration files only.
        root = HERE.parents[1]
        args = app.parser().parse_args(["preflight", "--root", str(root), "--freeze-sha",
               app.BASELINE, "--windows-sha", app.base.camera.WINDOWS_SHA,
               "--seed-a-sha", PINS["a"], "--seed-b-sha", PINS["b"]])
        with patch.object(app, "_extra", return_value={"lab": "fixture"}) as extra:
            bind = app.binding(args, root)
        extra.assert_called_once_with(root, app.BASELINE)
        self.assertEqual((bind["seed_sha256"], bind["freeze"], bind["count"]), (PINS, app.BASELINE, 10))
        self.assertFalse(hasattr(args, "seed_a") or hasattr(args, "private"))
        with TemporaryDirectory(dir=HERE) as tmp:
            args.freeze = Path(tmp)/"mock-freeze"
            args.freeze.write_bytes(b"mock")
            args.freeze_sha = "0"*64
            with self.assertRaisesRegex(ValueError, "freeze file"):
                app.binding(args, root)

    def test_git_binding_public_only(self):
        root = HERE.parents[1]
        old = root/"05_算法代码"/"eimmart_pair"
        sources = app._committed(root, app.BASELINE, [old/f for f in app.ORIGINAL])
        self.assertEqual(set(sources.values()), set(app.ORIGINAL.values()))
        with self.assertRaises(ValueError):
            app._committed(root, app.BASELINE, [HERE/"release22.py"])


class Storage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.v, self.i = self.root/"private", self.root/"images"
        self.cases = {g: [g+str(j) for j in range(1, 6)] for g in sel.GROUPS}
        self.calls = []

    def render(self, _, token):
        self.calls.append(token)
        return ("image"+token).encode(), ("truth"+token).encode(), dict(test=True)

    def generate(self, render=None):
        return db.batch(self.v, self.i, BIND, self.cases, nullcontext, render or self.render)

    def test_checkpoint_before_publication_and_resume(self):
        def interrupt(cam, k):
            values = self.render(cam, k)
            if k == "b3":
                raise InterruptedError
            return values

        with self.assertRaises(InterruptedError):
            self.generate(interrupt)
        self.assertFalse(self.i.exists())
        self.assertFalse((self.v/"a").exists())
        self.assertFalse((self.v/"manifest.json").exists())
        with self.assertRaises(ValueError):
            db.reserve(self.v, self.i, dict(BIND, seed_sha256=dict(PINS, b="0"*64)))
        with self.assertRaises(ValueError):
            db.batch(self.v, self.i, BIND)
        d = self.v/"checkpoints/b/3"
        d.mkdir()
        (d/"image.npz.partial").write_bytes(b"imageb")
        stamp = self.generate()
        self.assertEqual(stamp, self.generate())
        self.assertEqual(stamp, db.batch(self.v, self.i, BIND))
        self.assertEqual(self.calls, self.cases["a"]+["b1", "b2", "b3", "b3", "b4", "b5"])
        self.assertEqual({f.name for f in self.i.iterdir()}, {"a", "b"})
        for g in sel.GROUPS:
            for key in db.KEYS:
                for folder, role in ((self.i, "image"), (self.v, "truth")):
                    view = folder/g/key
                    file = view/(role+".npz")
                    self.assertEqual(list(view.iterdir()), [file])
                    self.assertEqual(file.read_bytes(), (role+g+key).encode())
                    self.assertFalse(file.samefile(self.v/"checkpoints"/g/key/file.name))

    def test_outage_after_global_seal(self):
        first = db.old.batch

        def stop(d, images, *args):
            if images.name == "b":
                raise InterruptedError
            return first(d, images, *args)
        with patch.object(db.old, "batch", stop), self.assertRaises(InterruptedError):
            self.generate()
        stamp = app.digest((self.v/"manifest.json").read_bytes())
        self.assertFalse((self.v/"published.json").exists())
        self.assertEqual(self.generate(), stamp)
        self.assertEqual(db.batch(self.v, self.i, BIND), stamp)
        self.assertEqual(len(self.calls), 10)

    def test_damage_not_repaired(self):
        self.generate()
        for p in (self.i/"a/1/image.npz", self.v/"a/1/truth.npz", self.v/"manifest.json",
                  self.v/"checkpoints/b/4/image.npz", self.v/"checkpoints/a/5/truth.npz",
                  self.v/"checkpoints/b/2/checks.json", self.v/"published.json"):
            with self.subTest(p=p):
                old = p.read_bytes()
                p.write_bytes(b"{}")
                for run in (self.generate, lambda: db.batch(self.v, self.i, BIND)):
                    with self.assertRaises(ValueError):
                        run()
                p.write_bytes(old)
        (self.i/"a/1/truth.npz").write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            db.batch(self.v, self.i, BIND)
        self.assertEqual(len(self.calls), 10)

    def test_prescription_order_and_commitment(self):
        self.generate()
        self.cases["b"].reverse()
        with self.assertRaises(ValueError):
            self.generate()
        (self.v/"checkpoints/a/1/checks.json").unlink()
        with self.assertRaises(ValueError):
            self.generate()
        self.assertEqual(len(self.calls), 10)

    def test_disclosure_requires_external_score_and_manifest(self):
        stamp = self.generate()
        score, dst = self.root/"mock-score", self.root/"disclosure"
        score.write_bytes(b"synthetic scoring attestation")
        args = dict(score_file=score, score_sha=app.digest(score.read_bytes()), confirm_scored=True,
                    manifest_sha=stamp, disclose_to=dst)
        for k, bad in (("confirm_scored", False), ("score_sha", "0"*64), ("manifest_sha", "0"*64)):
            with self.assertRaises(ValueError):
                app._disclose(NS(**dict(args, **{k: bad})), BIND, stamp, FAKES)
        self.assertFalse(dst.exists())
        app._disclose(NS(**args), BIND, stamp, FAKES)
        rec = json.loads(dst.read_bytes())
        self.assertEqual({g: bytes.fromhex(rec["seed_hex"][g]) for g in sel.GROUPS}, FAKES)
        self.assertEqual(rec["manifest_sha256"], stamp)
