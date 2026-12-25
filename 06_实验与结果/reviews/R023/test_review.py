"""R023. No production entry points. Only fixed source excerpts, public geometry and fakes."""
import ast
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import unittest
from collections import namedtuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "7c3f18798607948dfe09f94fc02117b7587deb51"
WINDOWS = [("20080312", 47475, 53), ("20080629", 70366, 53), ("20080326", 16923, 48)]
OUT = {}


def public(name):
    if name not in ("lalt_score_io/decoder.py", "lalt_flags/flags.py", "lalt_orbit/track_windows.csv"):
        raise ValueError("not an approved public object")
    return subprocess.check_output(
        ["git", "show", REV + ":04_月球数据/" + name], cwd=HERE).decode("utf-8")


def pure(source, names, **inputs):
    # Keep only the selected top-level definitions. Never import the target packages.
    tree = ast.parse(source)
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names.split():
            kept.append(node)
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id in names.split()
                                               for t in node.targets):
            ast.literal_eval(node.value)
            kept.append(node)
    tree.body = kept
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)):
        raise ValueError("unexpected import")
    env = dict(np=np, math=math, re=re, datetime=datetime, dataclass=dataclass, field=field, **inputs)
    exec(compile(tree, "approved fragment", "exec"), env)
    return NS(**{k: env[k] for k in names.split()})


raw = (HERE / "extracts.json").read_bytes().replace(b"\r\n", b"\n")
if hashlib.sha256(raw).hexdigest() != "7ced6d57c6dd82e644244b9431783c24d66c37da95772e20180c39df8a4b38ba":
    raise ValueError("review excerpts changed")
EXTRACTS = json.loads(raw)


def sample(name):
    spans = EXTRACTS[name + ".py"]
    if not all(len(s["body"]) == s["end"] - s["line"] + 1 for s in spans):
        raise ValueError("unexpected source lines")
    return "\n\n".join("\n".join(s["body"]) for s in spans)


C = pure(sample("compare_track"), "DAYS METHODS CONTROLS READINGS position distance quarantined "
         "quality edge estimate reference error moments errors gain total combine trial_rows")
OLD = pure(sample("earlier_compare_track"), "quality", quarantined=C.quarantined)
A = pure(sample("accept_track"), "hash64 values", METHODS=C.METHODS, READINGS=C.READINGS)
NEW = pure(sample("revised_accept_track"), "STATES hash64 values", METHODS=C.METHODS, READINGS=C.READINGS)
B = pure(sample("predict_track"), "binding", METHODS=C.METHODS, DOMAINS=("common", "fixed"))
Record = namedtuple("Record", "day row offset data")
Observation = namedtuple("Observation", "key elevation_m axis_to_radial_deg issues")
O = pure(sample("one_comparison"), "allowed_records reduced", decoder=NS(Record=Record),
         DAYS={d: NS(last=start+n-1) for d, start, n in WINDOWS})


def require(value, why):
    if not value:
        raise ValueError(why)


D = pure(public("lalt_score_io/decoder.py"), "_fixed _check_record _quality",
         WIDTH=162, Record=Record, Observation=Observation, _require=require)
F = pure(public("lalt_flags/flags.py"), "CounterColumn Segment Link Alignment Pulse Pair "
         "_ti _partition _index align _pulse _pair", DAYS={"fake": NS(first=1, last=3, ts_rows=3, rd_rows=4)})
S = pure(sample("sensor"), "HEIGHT WIDTH HALF SCALE MIN_DN SCIENCE to_if strips_at",
         orbit=NS(world=lambda lon, lat: (lon, lat, 0), PIDS=("A", "B")),
         Strip=namedtuple("Strip", "data top"))


def geometry():
    text = public("lalt_orbit/track_windows.csv").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != "f16b15aecea0ec26d6bba1ae89506db544d64200007f96ea3db3ed733292ae1f":
        raise ValueError("public window definition changed")
    return list(csv.DictReader(io.StringIO(text)))


def fake(day, row, utc, lon, lat):
    return dict(day=day, row=row, utc=utc, lon=lon, lat=lat, issues=[], height_m=0, status_next=None)


def record(h=b"   -1.234"):
    k = NS(row=2, day="fake", utc="2000-01-01T00:00:01.000", east_udeg=0, north_udeg=0)
    line = bytearray(b"!" * 160 + b"\r\n")
    line[10:34] = k.utc.encode().ljust(24)
    line[34:58] = b"    0.000000" * 2
    line[58:67] = h.rjust(9)
    line[102:138] = b"-1.000000".rjust(14) + b"0.000000".rjust(11)*2
    body = b"X"*162 + b"Y"*162 + line
    r, = O.allowed_records((k,), {"fake": body})
    return k, r


def delivery(day, start, i, day_index):
    # Each method shares both masks. Synthetic errors: +3 vs 0 on one pass,
    # 0 vs +1 on the other two, always followed by a zero.
    item = dict(date=day, row=str(start+i), utc=f"2000-01-01T00:00:{i:02d}.000",
                lon_E="0", lat_N=str(i*.0495))
    binding = B.binding(item, "fake", i+1)
    truth = -7 + i
    scores = {}
    for m in C.METHODS:
        dz = (0 if m == "gs" else 3) if day_index == 0 else (1 if m == "gs" else 0)
        value = truth + (dz if i % 2 == 0 else 0)
        scores[m] = dict.fromkeys(C.READINGS, value)
        scores[m].update(n=9409, guard40=True, clearance_m=96., nominal30=True,
                         nominal40=True, nominal50=True, disks=[[value]*17 for _ in range(3)])
    result = dict(status="ok", estimands={"common": scores, "fixed": scores},
                  counts={"common": 9409, "fixed": 9409},
                  native_support={m: dict(nominal40=True) for m in C.METHODS},
                  sparse={"comparison": "consistent"}, h0_proxy={"category": "other"})
    observation = Observation(NS(day=day, row=start+i), truth, 0, ())
    return (binding, result), observation


def frame():
    entries, observations, pulses, pairs = [], [], [], []
    for j, (d, first, n) in enumerate(WINDOWS):
        for i in range(n):
            entry, obs = delivery(d, first, i, j)
            entry[0]["sequence"] = len(entries)+1
            entries.append(entry)
            observations.append(obs)
            pulses.append(dict(day=d, row=first+i, notices=[], pps="NON", start_mode="NML", threshold="LO"))
            if i < n-1:
                pairs.append(dict(day=d, row=first+i, next_row=first+i+1, notices=[], status_ok=True))
    return entries, observations, pulses, pairs


def combined():
    entries, *args = frame()
    return C.combine(entries, O.reduced(*args))


def groups(rows):
    return {d: [x for x in rows if x["day"] == d] for d, _, _ in WINDOWS}


class Review(unittest.TestCase):
    def test_public_geometry_only(self):
        rows = geometry()
        self.assertEqual([(r["date"], int(r["row"])) for r in rows],
                         [(d, start+i) for d, start, n in WINDOWS for i in range(n)])
        self.assertEqual(C.DAYS, tuple(d for d, _, _ in WINDOWS))
        result = {}
        for day, _, n in WINDOWS:
            block = [r for r in rows if r["date"] == day]
            positions = [fake(day, int(r["row"]), r["utc"], float(r["lon_E"]), float(r["lat_N"]))
                         for r in block]
            t, z, gaps = [], [], []
            for a, b in zip(positions, positions[1:]):
                seconds = (datetime.fromisoformat(b["utc"]) - datetime.fromisoformat(a["utc"])).total_seconds()
                p, q = map(math.radians, (a["lat"], b["lat"]))
                u = math.sin((q-p)/2)**2 + math.cos(p)*math.cos(q)*math.sin(math.radians(b["lon"]-a["lon"])/2)**2
                metres = 3474800*math.asin(math.sqrt(u))
                self.assertAlmostEqual(metres, C.distance(a, b), places=6)
                inside = .9 <= seconds <= 1.1 and 1350 <= metres <= 1650
                self.assertEqual(C.edge(a, b) != "sampling", inside)
                if not inside:
                    gaps.append(a["row"])
                z.append(metres)
                t.append(seconds)
            self.assertFalse(any(map(C.quarantined, positions)))
            margins = []
            for pid in ("M1115627847LC", "M1115656261LC"):
                centers = [round(float(r["line_"+pid])) for r in block]
                margins.append(min(min(centers)-200, 52224-max(centers)-200))
                self.assertTrue(all(40 <= float(r["sample_"+pid]) < 5040 for r in block))
            self.assertGreaterEqual(min(margins), 0)
            result[day] = dict(n=n, neighboring=n-1, geometry_pass=n-1-len(gaps),
                               rejected_left_rows=gaps, seconds=[min(t), max(t)],
                               arc_m=[round(min(z), 3), round(max(z), 3)], strip_spare_lines=margins)
        OUT["published_geometry_only"] = result

    def test_slices_units_and_diagnostics(self):
        k, r = record()
        self.assertEqual((r.offset, len(r.data)), (324, 162))
        self.assertEqual([r.data[:10], r.data[67:102], r.data[138:160]], [bytes(10), bytes(35), bytes(22)])
        D._check_record(k, r)
        self.assertEqual(D._quality(k, r.data), Observation(k, -1234, 0., ()))
        for wrong in (r._replace(offset=162), r._replace(row=1), r._replace(data=r.data[:-1]),
                      r._replace(data=r.data.replace(b"2000-", b"2001-")),
                      r._replace(data=r.data.replace(b"0.000000", b"0.000001"))):
            self.assertRaises(ValueError, D._check_record, k, wrong)
        for literal in [b"", b"*********"]:
            key, bad = record(literal)
            self.assertIsNone(D._quality(key, bad.data).elevation_m)
        key, bad = record(b"11.001")
        y = D._quality(key, bad.data)
        self.assertEqual((y.elevation_m, y.issues), (11001, ("outside_planning_band",)))
        rows = combined()[:3]
        rows[1].update(height_m=y.elevation_m, issues=list(y.issues))
        old = [OLD.quality(r) for r in rows]
        fresh = [C.quality(r) for r in rows]
        self.assertEqual((old[1], fresh[1]), ("ts_flag", "ok"))
        self.assertEqual(len(C.errors(rows, "gs", select="edge")), 2)
        self.assertEqual(len(C.errors(rows, "gs", "clean", select="edge")), 0)
        OUT["fake_middle_11001_m"] = dict(old=old, revised=fresh, revised_edges=2, clean_edges=0)

    def test_counter_join_and_state(self):
        def ti(i):
            return str(i).encode().rjust(10)

        def join(rd):
            ts = F.CounterColumn("LALT_LGT_TS_fake", tuple(map(ti, [10, 20, 30])))
            other = F.CounterColumn("LALT_RD_fake", tuple(map(ti, rd)))
            return F.align("fake", ts, other, (F.Segment(1, 3, 1, 4),)).links

        def pulse(link, limit=b"LO"):
            return F._pulse(link, [NS(ti=ti(link.ti), codes=b"NON NML "+limit.ljust(4))])

        a, b, c = join([10, 15, 20, 30])
        self.assertEqual([x.rd_row for x in (a, b, c)], [1, 3, 4])
        self.assertIsNone(F._pair(pulse(a), pulse(b)).status_ok)
        self.assertIs(F._pair(pulse(b), pulse(c)).status_ok, True)
        self.assertIs(F._pair(pulse(b), pulse(c, b"HI")).status_ok, False)
        self.assertIsNone(F._pair(pulse(b), pulse(c, b"?")).status_ok)
        self.assertEqual([x.rd_row for x in join([10, 20, 20, 30])], [1, None, 4])
        for values in ([10, 20, 5, 30], [10, 20, "?", 30]):
            self.assertTrue(all(x.rd_row is None for x in join(values)))
        OUT["fake_ti"] = dict(ts=[10, 20, 30], rd=[10, 15, 20, 30], joined_rd_rows=[1, 3, 4],
                              equal_threshold_edges=[None, True])

    def test_day_address_and_boundaries(self):
        entries, obs, pulses, pairs = frame()
        reduced = O.reduced(obs, pulses, pairs)
        self.assertEqual([i for i, r in enumerate(reduced, 1) if r["status_next"] is None], [53, 106, 154])
        self.assertRaises(ValueError, C.combine, entries, reduced[:-1])
        self.assertRaises(ValueError, C.combine, entries, reduced[::-1])
        self.assertRaises(ValueError, O.reduced, obs, pulses[::-1], pairs)
        self.assertRaises(ValueError, O.reduced, obs, pulses, pairs[::-1])
        a, b = C.combine(entries, reduced)[:2]
        for mark, expected in [(None, "sensitivity"), (False, "quarantine"), (True, "sensitivity")]:
            a["status_next"] = mark
            self.assertEqual(C.edge(a, b), expected)
        self.assertRaises(ValueError, C.edge, a, dict(b, day="other"))
        self.assertRaises(ValueError, C.edge, a, dict(b, row=b["row"]+1))
        for millis in (899, 900, 1100, 1101):
            utc = f"2000-01-01T00:00:{millis/1000:06.3f}"
            self.assertEqual(C.edge(a, dict(b, utc=utc)) == "sampling", millis in (899, 1101))
        for t, inside in [("01:29:51.999", False), ("01:29:52.000", True),
                          ("03:00:08.000", True), ("03:00:08.001", False)]:
            self.assertEqual(C.quarantined({"utc": "2008-03-12T"+t}), inside)

    def test_signed_gain_and_missing(self):
        rows = combined()
        trials = list(C.trial_rows(rows))
        self.assertEqual(len({(x["id"], x["method"]) for x in trials}), 924)
        left = next(x for x in trials if x["method"] == "stereo")
        self.assertEqual((left["residual_m"], left["next_diff_error_m"]), (3, -3))
        both = groups(rows)
        delta = C.total(both, select="edge")
        two = C.total({d: both[d] for d in C.DAYS[1:]}, select="edge")
        self.assertAlmostEqual(delta["equal_pass_gain_m"]["stereo"], 1/3)
        self.assertEqual(two["equal_pass_gain_m"]["stereo"], -1)
        self.assertEqual((delta["evaluated"], two["evaluated"]), (151, 99))
        rows[1]["estimates"] = {}
        self.assertEqual(C.total(both, select="edge")["evaluated"], 149)
        for r in both[C.DAYS[-1]]:
            r["estimates"] = {}
        self.assertIsNone(C.total(both)["equal_pass_gain_m"]["stereo"])
        OUT["fake_reversal"] = dict(edge_gain_by_pass_m=[3, -1, -1], all_pass_m=round(1/3, 9),
                                    candidates_only_m=-1, edges_before=151, after_one_gap=149)

    def test_receipt_validation_gap(self):
        entries, *args = frame()
        # An internally hashed record can have a malformed result if received from a faulty producer.
        malformed = dict(status="typo", estimands={}, native_support={})
        A.values(dict(result=malformed, maps={}))
        self.assertRaises(ValueError, NEW.values, dict(result=malformed, maps={}))
        entries[-1] = (entries[-1][0], malformed)
        with self.assertRaisesRegex(KeyError, "sparse"):
            C.combine(entries, O.reduced(*args))
        malformed.update(sparse={"comparison": "unavailable"})
        with self.assertRaisesRegex(KeyError, "h0_proxy"):
            C.combine(entries, O.reduced(*args))
        # A nominal aperture is impossible when the shared mask count is zero.
        ok = entries[0][1]
        ok["counts"]["common"] = ok["counts"]["fixed"] = 0
        for q in ok["estimands"]["common"].values():
            q["n"] = 0
        keys = [*C.METHODS, "slopes", "images", "common", "fixed"]
        packet = dict(result=ok, maps=dict.fromkeys(keys, "a"*64))
        A.values(packet)
        self.assertRaises(ValueError, NEW.values, packet)
        ok["estimands"]["common"]["gs"]["center_m"] = None
        self.assertRaises(ValueError, A.values, packet)
        OUT["fake_payload_check"] = dict(unrecognized_status_passes=True,
                                         missing_metadata_key_errors=["sparse", "h0_proxy"],
                                         empty_mask_with_nominal_aperture_passes=True)

    def test_null_failure_and_mask_relation(self):
        entries, *args = frame()
        reduced = O.reduced(*args)
        reject = dict(status="weak", sparse=dict(comparison="unavailable"),
                      h0_proxy=dict(category="partial"), native_support={}, estimands={})
        for field_name in ("native_support", "estimands"):
            bad = {**reject, field_name: None}
            NEW.values(dict(result=bad, maps={}))
            entries[-1] = (entries[-1][0], bad)
            if field_name == "native_support":
                self.assertRaises(AttributeError, C.combine, entries, reduced)
            else:
                rows = C.combine(entries, reduced)
                self.assertRaises(AttributeError, list, C.trial_rows(rows))
        entries[-1] = (entries[-1][0], reject)
        self.assertEqual(len(list(C.trial_rows(C.combine(entries, reduced)))), 924)
        ok = entries[0][1]
        ok["estimands"]["fixed"] = {m: dict(r, n=9408) for m, r in ok["estimands"]["common"].items()}
        ok["counts"]["fixed"] = 9408
        ok["native_support"]["gs"]["nominal40"] = False
        keys = [*C.METHODS, "slopes", "images", "common", "fixed"]
        NEW.values(dict(result=ok, maps=dict.fromkeys(keys, "a"*64)))
        OUT["fake_revised_a929f57a"] = dict(null_accepted=["native_support", "estimands"],
                                            common_larger_than_fixed_accepted=True,
                                            native_gs_false_common_true_accepted=True)

    def test_sensor_synthetic(self):
        line = np.full((1, 5064), 32767, dtype="<i2")
        line[0, 41:44] = [-32753, -32752, -32768]
        q = S.to_if(line)[0]
        self.assertTrue(np.isnan(q[[0, 39, 41, 43, 5040, 5063]]).all())
        self.assertTrue(np.isfinite(q[[40, 42, 5039]]).all())
        self.assertLess(q[42], 0)
        self.assertAlmostEqual(float(q[40]), 1., places=6)
        self.assertRaises(ValueError, S.to_if, line.astype(">i2"))
        img = np.broadcast_to(line, (52224, 5064))
        camera = lambda y: NS(project=lambda xyz: (50, y), span=(40, 5040), nl=52224,
                              inside=lambda x, y: True)
        cams = {"A": camera(200.1), "B": camera(52024.0)}
        strips = S.strips_at(cams, 0, 0, [img, img])
        self.assertEqual([s.top for s in strips], [0, 51824])
        self.assertEqual(strips[1].data.shape, (400, 5064))
        cams["B"] = camera(52024.6)
        self.assertRaises(ValueError, S.strips_at, cams, 0, 0, [img, img])

    def test_stress_gate_only(self):
        # A single sample is a stub for the integration. No real footprint is evaluated.
        W = pure(sample("support_checks"), "stress", DIAMETERS=(20, 40, 60), OFFSETS=range(17),
                 weights=lambda: [([0], [0], np.ones(1))]*51)
        h, valid = np.array([[2.]]), np.array([[True]])
        q = dict(guard40=False, clearance_m=80., d40_m=2., shifted40_m=[2.]*8)
        self.assertIsNone(W.stress(h, valid, q))
        q["guard40"] = True
        self.assertRaises(ValueError, W.stress, h, valid, q)
        q["clearance_m"] = 81.
        self.assertEqual(W.stress(h, valid, q), [[2.]*17]*3)
        self.assertRaises(ValueError, W.stress, h, ~valid, q)

    def test_shared_support_counts_are_insufficient_alone(self):
        rows = combined()[:2]
        for method in C.METHODS:
            rows[int(method == "gs")]["estimates"]["common"][method]["d40_m"] = None
        self.assertEqual(C.total({"toy": rows})["evaluated"], 1)
        # Each method contributes once but the supports are disjoint.
        self.assertFalse(any(all(C.error(r, m) is not None for m in C.METHODS) for r in rows))


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Review))
    if not result.wasSuccessful():
        sys.exit(1)
    payload = json.dumps(OUT, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.write(payload)
    elif sys.argv[1:] or payload != (HERE / "examples.json").read_text("utf-8"):
        raise SystemExit("unknown option or audit examples changed")
    else:
        print("Audit examples match.")
