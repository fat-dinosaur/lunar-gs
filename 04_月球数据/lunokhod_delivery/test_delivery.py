"""Only synthetic payloads. Does not import readers for raw caches or formal predictions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunokhod_delivery import Eligibility, Seal, prepare
from lunokhod_delivery import delivery as api
from lunokhod_delivery.registry import digest, load_plan
from lunokhod_rdr import score_memory


def fake_height(j):
    return (j * 397) % 5001 - 2500


def imitations(plan):
    """Build 219 unrelated canary blocks. Non-whitelisted fields remain 0xa5."""
    packets = []
    j = 0
    for w in plan.windows:
        block = bytearray([0xa5]) * w.size
        for p in w.spots:
            struct.pack_into("<iI", block, p.base, p.met, p.tick)
            off = p.base + 40 * p.spot
            struct.pack_into("<iii", block, off, p.lon_e7, p.lat_e7,
                             1_737_400_000 + fake_height(j))
            j += 1
        packets.append((w.name, bytes(block)))
    return tuple(packets)


def change(packets, index, item):
    copy = list(packets)
    copy[index] = item
    return tuple(copy)


def modified(packets, index, offset, word):
    name, data = packets[index]
    return change(packets, index, (name, data[:offset] + word + data[offset+len(word):]))


def synthetic_reader(plan, packets):
    windows = tuple(w._replace(digest=sha256(block).hexdigest())
                    for w, (_, block) in zip(plan.windows, packets, strict=True))
    if not all(x.digest != y.digest for x, y in zip(windows, plan.windows, strict=True)):
        raise RuntimeError("fixtures must differ from every pinned packet")
    alternate = plan._replace(windows=windows)
    # Test-only replacement of the digest anchor, never a production API or switch.
    with patch.object(api, "PLAN_ID", digest(alternate)):
        return api.Reader(alternate)


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan()
        cls.packets = imitations(cls.plan)
        cls.reader = synthetic_reader(cls.plan, cls.packets)
        cls.rows = tuple(Eligibility(p.key, p.site, ()) for p in cls.reader.spots)
        cls.seal = Seal(*(sha256(s).hexdigest() for s in
                          (b"toy-output", b"toy-rules", b"toy-code")), "unit_test")
        cls.heights = {p.key: fake_height(j) for j, p in enumerate(cls.reader.spots)}

    def inputs(self, reader=None, rows=None, packets=None):
        rd = reader or self.reader
        if digest(rd.plan) == api.PLAN_ID:
            raise RuntimeError("test grant cannot target production")
        rows = self.rows if rows is None else rows
        req = rd.request(self.seal, rows)
        receipt = b"synthetic-only:" + sha256(req).digest()
        return dict(rows=rows, seal=self.seal, packets=packets or self.packets, receipt=receipt,
                    verify=lambda request, proof: request == req and proof == receipt)

    def assert_stop(self, result, reason):
        self.assertEqual(result.stop, reason)
        self.assertFalse(result.same_complete or result.cross_complete)
        self.assertEqual(tuple(row.key for row in result.points), self.plan.keys())
        self.assertEqual(tuple(e.edge for e in result.edges), self.plan.edges)
        self.assertTrue(all(p.height_mm is None and reason in p.flags for p in result.points))
        self.assertTrue(all(e.delta_mm is None and reason in e.flags_a and reason in e.flags_b
                            for e in result.edges))

    def test_public_bootstrap_and_live_anchor(self):
        actual = prepare()
        self.assertEqual(digest(actual.plan), api.PLAN_ID)
        self.assertNotEqual(digest(self.reader.plan), api.PLAN_ID)
        self.assertEqual(len(actual.spots), 1266)
        self.assertEqual(len({p.site for p in actual.spots}), 219)
        self.assertEqual(len({p.key.rsplit("/", 1)[0] for p in actual.spots}), 612)
        self.assertEqual(sum(w.size for w in actual.plan.windows), 156672)
        self.assertEqual(Counter(e.kind for e in actual.plan.edges), {"same":696, "cross":1883})
        self.assertEqual(Counter(p.spot for p in actual.spots), {1:33, 2:7, 3:612, 4:612, 5:2})
        self.assertEqual(sum(p.tick >= 2**31 for p in actual.spots), 579)
        with self.assertRaises(ValueError):
            api.Reader(self.reader.plan)
        with self.assertRaises(ValueError):
            api.Reader(self.plan._replace(edges=self.plan.edges[:-1]))
        with patch.object(score_memory, "read_radius_mm") as adapter:
            self.assert_stop(actual.deliver(**self.inputs()), "grant_rejected")
            adapter.assert_not_called()

    def test_only_approved_offsets_and_endpoint_sign(self):
        events = []
        original = struct.unpack_from

        def spy(fmt, buf, off):
            events.append((fmt, id(buf) if fmt != "<i" else len(buf), off))
            return original(fmt, buf, off)

        expected = []
        for w, (_, block) in zip(self.reader.plan.windows, self.packets, strict=True):
            for p in w.spots:
                expected.extend([("<iI", id(block), p.base), ("<ii", id(block), p.base+40*p.spot)])
        expected.extend(("<i", 256, 40*p.spot+8) for p in self.reader.spots)
        with patch("struct.unpack_from", side_effect=spy):
            result = self.reader.deliver(**self.inputs())
        self.assertEqual(events, expected)
        self.assertIsNone(result.stop)
        self.assertTrue(result.same_complete and result.cross_complete)
        self.assertEqual(len(result.points), 1266)
        self.assertEqual(tuple(e.edge for e in result.edges), self.plan.edges)
        for r in result.points:
            self.assertEqual((r.height_mm, r.flags), (self.heights[r.key], ()))
        for row in result.edges:
            self.assertEqual(row.delta_mm, self.heights[row.edge.b] - self.heights[row.edge.a])
        self.assertNotIn("synthetic-only", repr(result))
        self.assertNotIn("bytearray", repr(result))

    def test_before_authorization_no_access(self):
        args = self.inputs()
        cases = [("grant_absent", dict(receipt=None)), ("grant_absent", dict(verify=True)),
                 ("grant_rejected", dict(receipt=b"altered")),
                 ("grant_rejected", dict(verify=lambda *_: 1)),
                 ("grant_error", dict(verify=lambda *_: 1/0)),
                 ("invalid_seal", dict(seal=None)),
                 ("invalid_seal", dict(seal=self.seal._replace(predictions_sha256="bad")))]
        for field in self.seal._fields:
            value = "replayed" if field == "run_id" else "c"*64
            cases.append(("grant_rejected", dict(seal=self.seal._replace(**{field:value}))))
        flagged = change(self.rows, -1, self.rows[-1]._replace(flags=("support_incomplete",)))
        cases.append(("grant_rejected", dict(rows=flagged)))
        with patch.object(api, "_check_windows", side_effect=AssertionError) as gate:
            for reason, overrides in cases:
                self.assert_stop(self.reader.deliver(**(args | overrides)), reason)
            gate.assert_not_called()

    def test_malformed_rosters_keep_denominator(self):
        a, b = self.rows[:2]
        cases = [("roster_count", self.rows[:-1]), ("roster_count", self.rows+(a,)),
                 ("roster_identity", (b, a)+self.rows[2:]),
                 ("roster_identity", (b,)+self.rows[1:]),
                 ("roster_identity", (a._replace(site="other"),)+self.rows[1:]),
                 ("roster_identity", (a._replace(key="1028/13577/2"),)+self.rows[1:]),
                 ("roster_flags", (a._replace(flags=("unknown",)),)+self.rows[1:]),
                 ("roster_flags", (a._replace(flags=("quality_rejected",)*2),)+self.rows[1:])]
        with patch("struct.unpack_from") as decode:
            for reason, rows in cases:
                self.assert_stop(self.reader.deliver(rows=rows), reason)
            decode.assert_not_called()

    def test_window_identity_before_any_decode(self):
        p = self.packets
        name, block = p[-1]
        cases = [("packet_count", p[:-1]), ("packet_count", p+p[:1]),
                 ("packet_identity", p[:1]+p[:1]+p[2:]),
                 ("packet_identity", p[:-2]+p[-2:][::-1]),
                 ("packet_shape", change(p, -1, (name, bytearray(block)))),
                 ("packet_shape", change(p, -1, (name, block[:-1]))),
                 ("packet_digest", modified(p, -1, 12, b"\x01"))]
        args = self.inputs()
        with patch("struct.unpack_from") as decode:
            for reason, values in cases:
                self.assert_stop(self.reader.deliver(**(args | dict(packets=values))), reason)
            decode.assert_not_called()

    def test_last_identity_failure_blocks_first_radius(self):
        p = self.reader.spots[-1]
        for off, val, reason in [(0,p.met,"clock_identity"), (4,p.tick,"clock_identity"),
                                 (40*p.spot,p.lon_e7,"position_identity"),
                                 (40*p.spot+4,p.lat_e7,"position_identity")]:
            changed = modified(self.packets, -1, p.base+off, struct.pack("<I", val ^ 1))
            reader = synthetic_reader(self.plan, changed)
            with patch.object(score_memory, "read_radius_mm") as spy:
                self.assert_stop(reader.deliver(**self.inputs(reader, packets=changed)), reason)
                spy.assert_not_called()

    def test_invalid_radius_and_ineligible_key_are_retained(self):
        keys = self.reader.spots
        packets = self.packets
        for p, value in zip(keys[:3], (-1, 0, -2), strict=True):
            packets = modified(packets, 0, p.base+40*p.spot+8, struct.pack("<i", value))
        reader = synthetic_reader(self.plan, packets)
        flags = ("prediction_missing", "support_incomplete")
        roster = change(self.rows, 3, self.rows[3]._replace(flags=flags))
        with patch.object(score_memory, "read_radius_mm", wraps=score_memory.read_radius_mm) as spy:
            result = reader.deliver(**self.inputs(reader, roster, packets))
        self.assertEqual(spy.call_count, 1265)
        self.assertEqual([p.flags for p in result.points[:4]],
                         [("radius_missing",), ("radius_nonpositive",), ("radius_nonpositive",), flags])
        self.assertIsNone(result.stop)
        self.assertFalse(result.same_complete or result.cross_complete)
        self.assertEqual(len(result.points), 1266)
        self.assertEqual(len(result.edges), 2579)
        bad = {p.key: p.flags for p in result.points[:4]}
        for item in result.edges:
            a, b = item.edge.a, item.edge.b
            self.assertEqual((item.flags_a, item.flags_b), (bad.get(a, ()), bad.get(b, ())))
            self.assertEqual(item.delta_mm is None, a in bad or b in bad)
        self.assertTrue(all(p.height_mm is None for p in result.points[:4]))

    def test_single_frame_site_does_not_invalidate_unrelated_cross_pairs(self):
        cross = {k for e in self.plan.edges if e.kind == "cross" for k in (e.a, e.b)}
        i = next(i for i, r in enumerate(self.rows) if r.key not in cross)
        rows = change(self.rows, i, self.rows[i]._replace(flags=("quality_unresolved",)))
        result = self.reader.deliver(**self.inputs(rows=rows))
        self.assertFalse(result.same_complete)
        self.assertTrue(result.cross_complete)
        self.assertEqual(sum(p.height_mm is None for p in result.points), 1)
        self.assertEqual(sum(e.delta_mm is None for e in result.edges), 1)

    def test_pending_scope_and_minimal_reference(self):
        from lunokhod_delivery.review import pending
        base = Path(__file__).resolve().parent
        self.assertEqual((base/"requests.csv").read_text("ascii"), pending(self.plan))
        spec = json.loads((base/"reference.json").read_text("utf8"))
        self.assertEqual(spec["plan_sha256"], digest(self.plan))
        self.assertEqual(set(spec["only_columns"]), {"same_id", "delta_mm", "flags_a", "flags_b"})
        edges = [e for e in self.plan.edges if e.kind == "same"]
        self.assertEqual(len(edges), spec["join"]["row_count"])
        from lunokhod_delivery.registry import PINS
        self.assertEqual(PINS["edges.csv"], spec["join"]["sha256_lf"])

    def test_zero_difference_is_valid_and_names_are_not_payloads(self):
        p = self.reader.spots[1]
        packets = modified(self.packets, 0, p.base+40*p.spot+8,
                           struct.pack("<i", 1_737_400_000 + fake_height(0)))
        reader = synthetic_reader(self.plan, packets)
        result = reader.deliver(**self.inputs(reader, packets=packets))
        a = reader.spots[0].key
        edge = next(e for e in result.edges if (e.edge.a, e.edge.b) == (a, p.key))
        self.assertEqual(edge.delta_mm, 0)
        self.assertTrue(result.same_complete)
        self.assertNotIn(str(fake_height(0)), repr(result.points[0]))
        self.assertNotIn("delta_mm", repr(edge))

    def test_no_io_after_preparation_and_wrong_endian_stops(self):
        args = self.inputs()
        with patch("builtins.open", side_effect=AssertionError), \
                patch("io.open", side_effect=AssertionError), \
                patch("socket.socket", side_effect=AssertionError):
            self.assertTrue(self.reader.deliver(**args).same_complete)
        spot = self.reader.spots[0]
        packet = modified(self.packets, 0, spot.base, struct.pack(">iI", spot.met, spot.tick))
        reader = synthetic_reader(self.plan, packet)
        with patch.object(score_memory, "read_radius_mm") as spy:
            self.assert_stop(reader.deliver(**self.inputs(reader, packets=packet)), "clock_identity")
            spy.assert_not_called()

    def test_blocked_roster_retains_attested_flags(self):
        flags = ("quality_rejected", "registration_failed")
        rows = change(self.rows, 0, self.rows[0]._replace(flags=flags))
        args = self.inputs(rows=rows)
        args["receipt"] = None
        result = self.reader.deliver(**args)
        self.assert_stop(result, "grant_absent")
        self.assertEqual(result.points[0].flags, flags + ("grant_absent",))
        self.assertTrue(any(edge.flags_a == result.points[0].flags for edge in result.edges))
        with patch.object(score_memory, "read_radius_mm") as spy:
            rows = tuple(r._replace(flags=("metadata_unverified",)) for r in self.rows)
            result = self.reader.deliver(**self.inputs(rows=rows))
            spy.assert_not_called()
            self.assertFalse(result.same_complete or result.cross_complete)
            self.assertEqual(len(result.edges), 2579)
            self.assertTrue(all(p.height_mm is None for p in result.points))

    def test_adapter_exception_suppresses_partial_values(self):
        with patch.object(score_memory, "read_radius_mm",
                          side_effect=[1_737_400_123, ValueError("unrecognized")]):
            self.assert_stop(self.reader.deliver(**self.inputs()), "adapter_error")


if __name__ == "__main__":
    unittest.main()
