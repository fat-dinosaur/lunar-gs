"""Complete public roster with synthetic bytes only. No archive, predictions or grant."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from next_delivery import extract
from next_delivery import delivery as api

SPOTS = api._SPOTS
OFFSETS = (48, 88, 128, 168, 208)  # From one-based FMT positions 49, 89, 129, 169, 209.


def fixture(*, offset=0, faults=(), special=()):
    """Construct a complete artificial batch. No external blocks or digest inputs."""
    buffers = {name: bytearray([0xA5])*n for name, n, _ in api._WINDOWS}
    radii = [1_737_400_000 + offset + (i*137 % 997) - 500 for i in range(len(SPOTS))]
    for i, n in special:
        radii[i] = n
    for p, r in zip(SPOTS, radii, strict=True):
        b = buffers[p.window]
        k = p.base+OFFSETS[p.slot-1]
        lon = p.lon if p.lon < 1_800_000_000 else p.lon-3_600_000_000
        struct.pack_into("<iI", b, p.base, p.met, p.tick)
        struct.pack_into("<ii", b, k-8, lon, p.lat)
        b[k:k+4] = r.to_bytes(4, "little", signed=True)
        struct.pack_into("<I", b, k+28, p.flag)
        struct.pack_into("<H", b, p.base+240, p.angle)
    for w, pos in faults:
        buffers[w][pos] ^= 1
    blobs = {w:bytes(b) for w, b in buffers.items()}
    test_only = tuple((w, len(b), sha256(b).hexdigest()) for w, b in blobs.items())
    if {t[2] for t in test_only} & {t[2] for t in api._WINDOWS}:
        raise RuntimeError("synthetic digest collision")
    return blobs, test_only, radii


class MemoryOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets, cls.synthetic, cls.radii = fixture()
        cls.mask = {p.key: True for p in SPOTS}

    def test_live_pins_reject_every_fake_before_decode(self):
        self.assertEqual((len(self.synthetic), len(SPOTS), len(api._EDGES)), (436, 3148, 10749))
        with patch("struct.unpack_from", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "packet_integrity"):
            extract(self.packets, self.mask)

    def test_bad_shapes_and_last_hash_block_even_first_metadata(self):
        bad = self.packets.copy()
        w, blob = bad.popitem()
        masks = self.mask.copy()
        k, _ = masks.popitem()
        with patch.object(api, "_WINDOWS", self.synthetic), patch("struct.unpack_from", side_effect=AssertionError):
            for mask in (masks, self.mask|{"other":True}, self.mask|{k:1}, self.mask|{k:None}, []):
                with self.assertRaises(ValueError):
                    extract(self.packets, mask)
            for packets in [bad, self.packets|{"unknown":blob}, bad|{w:blob[:-1]}, bad|{w:bytearray(blob)},
                            bad|{w:blob[:-1]+bytes([blob[-1]^1])}, list(self.packets)]:
                with self.assertRaises(ValueError):
                    extract(packets, self.mask)

    def test_last_ineligible_key_still_blocks_all_radius_reads(self):
        p = SPOTS[-1]
        frozen = struct.unpack_from
        def metadata_only(fmt, *args):
            self.assertNotEqual(fmt, "<i")
            return frozen(fmt, *args)
        for pos, reason in [(0,"clock"), (4,"clock"), (40*p.slot,"position"),
                            (40*p.slot+4,"position"), (40*p.slot+36,"quality"), (240,"quality")]:
            packets, fake, _ = fixture(faults=[(p.window,p.base+pos)])
            with self.subTest(pos=pos), patch.object(api, "_WINDOWS", fake), \
                    patch("struct.unpack_from", new=metadata_only), self.assertRaisesRegex(ValueError, reason):
                extract(packets, self.mask|{p.key:False})

    def test_sparse_read_whitelist_and_no_io(self):
        mask = {p.key:i%3 != 1 for i, p in enumerate(SPOTS)}
        accesses, expected = [], []
        orig = struct.unpack_from
        def audited(fmt, buf, offset):
            accesses.append((fmt, id(buf), offset))
            return orig(fmt, buf, offset)
        for p in SPOTS:
            buf = id(self.packets[p.window])
            o = p.base + OFFSETS[p.slot-1]
            expected.extend([("<iI",buf,p.base), ("<ii",buf,o-8), ("<I",buf,o+28), ("<H",buf,p.base+240)])
        expected.extend(("<i",id(self.packets[p.window]),p.base+OFFSETS[p.slot-1]) for p in SPOTS if mask[p.key])
        with patch.object(api,"_WINDOWS",self.synthetic), patch("struct.unpack_from",new=audited), \
                patch("builtins.open",side_effect=AssertionError), patch("io.open",side_effect=AssertionError), \
                patch("socket.socket",side_effect=AssertionError), patch("subprocess.Popen",side_effect=AssertionError):
            rows = extract(dict(reversed(self.packets.items())), dict(reversed(mask.items())))
        self.assertEqual(accesses, expected)
        self.assertEqual([r["local_id"] for r in rows], list(self.mask))
        self.assertEqual(len(rows), 3148)
        zeros = {}
        for i, (r, p) in enumerate(zip(rows, SPOTS, strict=True)):
            v = self.radii[i]
            d = v-zeros.setdefault(p.window, v) if mask[p.key] else None
            self.assertEqual(r, dict(window=p.window, local_id=p.key, relative_mm=d,
                                     reason="" if d is not None else "prediction_missing"))

    def test_millimeter_sign_translation_and_all_edges(self):
        shifted, fake, _ = fixture(offset=202405)
        with patch.object(api, "_WINDOWS", self.synthetic):
            rows = extract(self.packets, self.mask)
        with patch.object(api, "_WINDOWS", fake):
            self.assertEqual(extract(shifted, self.mask), rows)
        self.assertEqual({type(r["relative_mm"]) for r in rows}, {int})
        self.assertEqual(sum(SPOTS[i].base == SPOTS[j].base for i,j in api._EDGES), 4202)
        for i, j in api._EDGES:
            self.assertEqual(rows[j]["relative_mm"]-rows[i]["relative_mm"], self.radii[j]-self.radii[i])
        self.assertLess(max(abs(r["relative_mm"]) for r in rows), 1000)

    def test_missing_first_valid_zero_and_precision(self):
        window = next(w for w, n, _ in self.synthetic if n == 768)
        ids = [i for i, p in enumerate(SPOTS) if p.window == window]
        self.assertGreaterEqual(len(ids), 6)
        # 1 mm changes at lunar radii disappear in float32, and signed -1 must never wrap.
        base = 1_737_400_001
        sample = [-1, 0, -2, base, base+1, base-1]
        packets, fake, _ = fixture(special=list(zip(ids, sample)))
        with patch.object(api, "_WINDOWS", fake):
            rows = extract(packets, self.mask)
        points = [rows[i] for i in ids[:6]]
        self.assertEqual([r["reason"] for r in points],
                         ["radius_missing","radius_nonpositive","radius_nonpositive","","",""])
        self.assertEqual([r["relative_mm"] for r in points], [None,None,None,0,1,-1])
        packets, fake, _ = fixture(special=[(0, 2**31-1), (1,2**31-1)])
        with patch.object(api, "_WINDOWS", fake):
            rows = extract(packets, self.mask)
        self.assertEqual([(r["relative_mm"],r["reason"]) for r in rows[:2]], [(0,""), (0,"")])

    def test_skipped_first_and_singleton_anchors(self):
        # Windows 1 and 2 have two points each. The first one contains no valid endpoint.
        packets, fake, _ = fixture(special=[(0,-1), (1,0), (2,2**31-1), (3,1)])
        with patch.object(api, "_WINDOWS", fake):
            rows = extract(packets, self.mask|{SPOTS[2].key: False})
        self.assertEqual([(x["relative_mm"], x["reason"]) for x in rows[:4]],
                         [(None,"radius_missing"), (None,"radius_nonpositive"),
                          (None,"prediction_missing"), (0,"")])

    def test_no_eligible_returns_full_roster_without_radius_access(self):
        raw = struct.unpack_from
        def spy(fmt, *args):
            self.assertNotEqual(fmt, "<i")
            return raw(fmt, *args)
        with patch.object(api, "_WINDOWS", self.synthetic), patch("struct.unpack_from", new=spy):
            rows = extract(self.packets, dict.fromkeys(self.mask, False))
        self.assertEqual(rows, [dict(window=p.window,local_id=p.key,relative_mm=None,
                                     reason="prediction_missing") for p in SPOTS])
