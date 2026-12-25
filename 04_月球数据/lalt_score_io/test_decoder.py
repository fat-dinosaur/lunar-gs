"""Synthetic records only. This fixture reads exactly three labels and one public index."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from . import decoder as io


DAYS = ("20080312", "20080629", "20080326")
NROWS = (77885, 79235, 78737)


def _digest(blob):
    return sha256(blob).hexdigest()


def permitted_metadata():
    # Support both the dedicated worktree and an integrated checkout.
    repo = Path(__file__).resolve().parents[2]
    if repo.parent.name == "worktrees" and repo.parent.parent.name == "local":
        repo = repo.parents[2]
    base = repo/"local"/"lalt_sites"
    paths = [base/(day+".lbl") for day in DAYS]
    idx = repo/"04_月球数据"/"lalt_orbit"/"track_windows.csv"
    for p in paths+[idx]:
        if p.resolve() != p or p.stat().st_nlink != 1:
            raise ValueError("unexpected metadata indirection")
    labels = tuple(p.read_bytes() for p in paths)
    raw = idx.read_bytes().replace(b"\r\n", b"\n")
    if _digest(raw) != io.INDEX_SHA256:
        raise ValueError("register changed")
    # Only date, row, UTC and the two coordinates. No other column is decoded.
    names, *body = [tuple(x.decode("ascii") for x in line.split(b",", 5)[:5])
                    for line in raw.splitlines()]
    if names != ("date", "row", "utc", "lon_E", "lat_N"):
        raise ValueError("index schema")
    return labels, tuple(body)


def synthetic_header():
    return b"#TI UT LONGITUDE LATITUDE ELEVATION SYNTHETIC COLUMN NAMES".ljust(160)+b"\r\n"


def fixed(micro):
    return ("%d.%06d" % divmod(micro, 1_000_000)).encode("ascii").rjust(12)


def synthetic_record(k, height=b"-1.234", vector=(b"0.600000", b"0.000000", b"0.800000")):
    # Arbitrary non-ASCII sentinels where the reader must never parse a field.
    data = bytearray(b"\xfe"*160+b"\r\n")
    data[10:34] = k.utc.encode("ascii").rjust(24)
    data[34:46] = fixed(k.east_udeg)
    data[46:58] = fixed(k.north_udeg)
    data[58:67] = height.rjust(9)
    for (a, b), component in zip(((102, 116), (116, 127), (127, 138)), vector, strict=True):
        data[a:b] = component.rjust(b-a)
    return io.Record(k.day, k.row, 162*k.row, bytes(data))


def swap(seq, pos, value):
    return seq[:pos]+(value,)+seq[pos+1:]


def fragment(rec, a, b, part):
    return replace(rec, data=rec.data[:a]+part+rec.data[b:])


class DecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels, cls.columns = permitted_metadata()
        cls.keys = io.public_keys(cls.columns)
        cls.records = tuple(synthetic_record(k) for k in cls.keys)
        h = synthetic_header()
        sources = tuple(io.Source(d, "LALT_LGT_TS_"+d, (n+1)*162,
                                  _digest(("synthetic:"+d).encode()), _digest(h))
                        for d, n in zip(DAYS, NROWS, strict=True))
        cls.packets = tuple(io.DayPacket(s, label, h) for s, label in zip(sources, cls.labels, strict=True))
        cls.receipt = io.Release("E007", "MOON_ME_DE421", 1737400, "m", io.KEYS_SHA256,
                                 _digest(b"fake plan"), _digest(b"fake output"),
                                 _digest(b"fake witness"), _digest(b"fake claim"), sources,
                                 tuple((k.day, k.row) for k in cls.keys))

    def run_batch(self, **change):
        args = dict(receipt=self.receipt, keys=self.keys, packets=self.packets, records=self.records)
        return io.decode_batch(**(args | change))

    def reject(self, code, **change):
        with self.assertRaisesRegex(io.Rejected, "^"+code+"$"):
            self.run_batch(**change)

    def sample(self, **fields):
        r = synthetic_record(self.keys[0], **fields)
        return self.run_batch(records=swap(self.records, 0, r))[0]

    def test_three_label_versions_and_sizes(self):
        for d, lab, n in zip(DAYS, self.labels, NROWS, strict=True):
            self.assertEqual(io.validate_label(d, lab), n)
            for other in DAYS:
                if d != other:
                    with self.assertRaisesRegex(io.Rejected, "label_layout"):
                        io.validate_label(other, lab)
        self.assertEqual([s.nbytes for s in self.receipt.expected_sources], [12617532, 12836232, 12755556])
        self.assertEqual(io.FRAME, "MOON_ME_DE421")
        self.assertEqual(io.REFERENCE_RADIUS_M, 1_737_400)

    def test_wrong_units_reference_and_offsets(self):
        lab = self.labels[0]
        for before, after, code in (
            (b'"KM"', b'"M"', "label_units_or_columns"),
            (b'"F9.3"', b'"F9.4"', "label_units_or_columns"),
            (b'= 59\r', b'= 60\r', "label_units_or_columns"),
            (b'1737.4 km', b'1737.0 km', "label_reference"),
            (b'DE421', b'DE430', "label_reference"),
            (b'"EAST"', b'"WEST"', "label_east"),
            (b'163 <BYTES>', b'162 <BYTES>', "label_layout"),
            (b'77885', b'77884', "label_layout"),
            (b'77886', b'77887', "label_layout"),
            (b'"F11.1"', b'"F11.2"', "label_sha256"),
        ):
            with self.subTest(mutation=before):
                self.assertIn(before, lab)
                with self.assertRaisesRegex(io.Rejected, code):
                    io.validate_label(DAYS[0], lab.replace(before, after, 1))

    def test_registry_denominator_and_order(self):
        self.assertEqual([sum(k.day == d for k in self.keys) for d in DAYS], [53, 53, 48])
        self.assertEqual([self.keys[i].row for i in (0, 52, 53, 105, 106, 153)],
                         [47475, 47527, 70366, 70418, 16923, 16970])
        self.reject("incomplete_index", keys=self.keys[:42])
        self.reject("index_address_or_time", keys=tuple(sorted(self.keys, key=lambda k: (k.day, k.row))))
        changed = replace(self.keys[0], north_udeg=self.keys[0].north_udeg+1)
        self.reject("public_key_digest", keys=swap(self.keys, 0, changed))

    def test_index_decimal_precision(self):
        row = self.columns[0]
        self.assertEqual(io.public_keys(swap(self.columns, 0, row[:4]+("54.267380",))), self.keys)
        for bad in ("54.2673801", "nan", "5.426738e1"):
            with self.assertRaisesRegex(io.Rejected, "index_precision"):
                io.public_keys(swap(self.columns, 0, row[:4]+(bad,)))

    def test_receipt_and_daily_source(self):
        for field in ("plan_sha256", "predictions_sha256", "witness_sha256", "claim_sha256"):
            self.reject("missing_receipt", receipt=replace(self.receipt, **{field: ""}))
        self.reject("wrong_release", receipt=replace(self.receipt, task="E005"))
        self.reject("wrong_release", receipt=None)
        self.reject("wrong_release", receipt=replace(self.receipt, keys_sha256=_digest(b"other")))
        s = self.receipt.expected_sources[0]
        for source in (replace(s, nbytes=s.nbytes-162), replace(s, product_id="LALT_LGT_TS_20080326"),
                       replace(s, table_sha256="0"*64)):
            self.reject("source_manifest", receipt=replace(self.receipt, expected_sources=swap(
                self.receipt.expected_sources, 0, source)))
        wrong = replace(self.packets[0], observed=replace(s, table_sha256=_digest(b"other")))
        self.reject("source_changed", packets=swap(self.packets, 0, wrong))
        self.reject("source_changed", packets=self.packets[::-1])
        self.reject("packet_count", packets=self.packets[:2])

    def test_prediction_reference_mismatch(self):
        for change in ({"frame": "MOON_PA"}, {"reference_radius_m": 1737.4},
                       {"reference_radius_m": 1737000}, {"prediction_unit": "km"}):
            self.reject("prediction_datum_or_units", receipt=replace(self.receipt, **change))

    def test_diagnostics_avoid_field_echo(self):
        self.assertNotIn("-1.234", repr(self.records[0]))
        self.assertNotIn("elevation_m=", repr(self.run_batch()[0]))
        self.assertNotIn("axis_to_radial_deg=", repr(self.run_batch()[0]))
        with self.assertRaises(io.Rejected) as caught:
            self.sample(height=b"secret")
        self.assertNotIn("secret", str(caught.exception))

    def test_header_hash_format_and_first_data_row(self):
        p = self.packets[0]
        self.reject("unapproved_header", packets=swap(self.packets, 0, replace(p, header=synthetic_header().lower())))
        for bad in (b" "*160+b"\r\n", b"x"*162, b"#short\r\n",
                    b"#TI       2008-03-12T12:12:12.345".ljust(160)+b"\r\n"):
            s = replace(p.observed, header_sha256=_digest(bad))
            self.reject("unapproved_header", receipt=replace(self.receipt, expected_sources=swap(
                self.receipt.expected_sources, 0, s)), packets=swap(self.packets, 0, io.DayPacket(s, p.label, bad)))

    def test_strict_target_subset(self):
        r = self.receipt
        wanted = r.requested[53:55]
        partial = replace(r, requested=wanted)
        data = self.records[53:55]
        packs = self.packets[1:2]
        result = self.run_batch(receipt=partial, packets=packs, records=data)
        self.assertEqual(len(result), 154)
        self.assertEqual([i for i, x in enumerate(result) if x.elevation_m is not None], [53, 54])
        self.assertEqual(result[0].issues, ("not_requested",))
        self.reject("record_count", receipt=partial, packets=packs, records=self.records)
        self.reject("packet_count", receipt=partial, packets=self.packets, records=data)
        for invalid in (wanted[::-1], wanted*2, ((DAYS[0], 1),)):
            self.reject("request_order_or_duplicates", receipt=replace(r, requested=invalid))
        self.reject("request_types", receipt=replace(r, requested=()))

    def test_width_address_row_and_offset(self):
        r = self.records[0]
        for bad in (r.data[:-1], r.data+b" ", r.data[:-2]+b" \n"):
            self.reject("record_width_or_crlf", records=swap(self.records, 0, replace(r, data=bad)))
        for wrong in (replace(r, offset=r.offset-162), replace(r, row=r.row+1), replace(r, day=DAYS[-1]),
                      self.records[1], replace(r, offset=r.offset+1)):
            self.reject("record_address", records=swap(self.records, 0, wrong))
        self.reject("record_count", records=self.records[:-1])

    def test_identity_before_any_science_field(self):
        r, k = self.records[-1], self.keys[-1]
        changes = ((10, 34, b" 2008-03-26T05:34:57.108", "utc_mismatch"),
                   (34, 46, fixed(k.east_udeg+1), "coordinate_mismatch"),
                   (46, 58, fixed(k.north_udeg-1), "coordinate_mismatch"))
        with patch.object(io, "_quality", side_effect=AssertionError("premature field read")):
            for a, b, part, code in changes:
                self.reject(code, records=swap(self.records, 153, fragment(r, a, b, part)))

    def test_signed_elevation_and_units(self):
        result = self.run_batch()
        self.assertTrue(all(p.elevation_m == -1234 and p.issues == () for p in result))
        self.assertTrue(all(p.instrument_flag is None for p in result))
        for raw, value in ((b"+0.001", 1), (b"0.000", 0), (b"-11.000", -11000), (b"11.000", 11000)):
            p = self.sample(height=raw)
            self.assertEqual((p.elevation_m, p.issues), (value, ()))
        self.assertEqual(self.sample(height=b"11.001").issues, ("outside_planning_band",))

    def test_missing_and_unknown_fields(self):
        for raw, code in ((b"", "elevation_blank"), (b"*********", "elevation_overflow")):
            p = self.sample(height=raw)
            self.assertEqual((p.elevation_m, p.issues), (None, (code,)))
        for x in (b"NaN", b"1.00", b"1.0000", b"1.2e+03", b"1,000", b"1234", b"\xff", b"\t1.000"):
            with self.assertRaisesRegex(io.Rejected, "invalid_fixed_decimal"):
                self.sample(height=x)

    def test_direction_and_absent_flags(self):
        x, y, z = b"0.600000", b"0.000000", b"0.800000"
        p = self.sample(vector=(x, y, z))
        q = self.sample(vector=(b"-"+x, y, b"-"+z))
        self.assertAlmostEqual(p.axis_to_radial_deg, q.axis_to_radial_deg, places=10)
        self.assertTrue(0 <= p.axis_to_radial_deg <= 90)
        vertical = self.sample(vector=(y, y, b"1.000000"))
        self.assertAlmostEqual(vertical.axis_to_radial_deg, 90-self.keys[0].north_udeg/1e6)
        for vector, problem in (((b"", y, z), "dir_x_blank"), ((x, b"***", z), "dir_y_overflow"),
                                ((y, y, y), "direction_norm"), ((b"1.000001", y, y), "direction_component")):
            row = self.sample(vector=vector)
            self.assertIn(problem, row.issues)
            self.assertIsNone(row.axis_to_radial_deg)

    def test_ignored_columns_are_opaque(self):
        reference = self.run_batch()
        r = self.records[0]
        for a, b in ((0, 10), (67, 102), (138, 149), (149, 160)):
            r = fragment(r, a, b, b"\x00"*(b-a))
        self.assertEqual(self.run_batch(records=swap(self.records, 0, r)), reference)
