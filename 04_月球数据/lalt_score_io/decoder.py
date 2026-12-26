"""Pure E007 LALT v2 batch decoder. The caller owns the I/O and the one-use release.

No paths, streams, CLI, environment switches, raw-table helper, or per-point
scoring API. A matching receipt is a consistency check, not authorization.
"""
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import json
import math
import re

WIDTH = 162
FRAME = "MOON_ME_DE421"
REFERENCE_RADIUS_M = 1_737_400
INDEX_SHA256 = "f16b15aecea0ec26d6bba1ae89506db544d64200007f96ea3db3ed733292ae1f"
KEYS_SHA256 = "d72da37439014e2bd40acfc45f871d0964153efae08cd2ff2d5d9eb8431bc27b"
ORDER_SHA256 = "042fc0afbf2a56be7f8fc5bfb04a68e464c52d8a82d686de00e677c009624004"
# Source order is fixed by the E007 position registry, not calendar sorting.
# date, data rows (excluding header), first and last target, exact PDS3 label.
_DAYS = (
    ("20080312", 77885, 47475, 47527, "8ea5f821a87b797b49feea52b085b6469ca7bfa035525cfd960b8fcefa7766da"),
    ("20080629", 79235, 70366, 70418, "05191e528e43caac05188350a795f56343a4611a3fda6bc6efcde5dc459efea7"),
    ("20080326", 78737, 16923, 16970, "4b78b4a410ddabb65e6fac5c2739b38b2d3c7b1a9b20606d5ca97c8aa0e68d7a"),
)
# 1-based, inclusive. No TI, spacecraft coordinates, range or range correction.
FIELDS = ("UT", "LONGITUDE", "LATITUDE", "ELEVATION",
          "X component of the LALT direction cosine",
          "Y component of the LALT direction cosine",
          "Z component of the LALT direction cosine")
_SCHEMA = (
    ("TIME", 11, 24, "N/A", "N/A"),
    ("ASCII_REAL", 35, 12, "F12.6", "DEGREE"),
    ("ASCII_REAL", 47, 12, "F12.6", "DEGREE"),
    ("ASCII_REAL", 59, 9, "F9.3", "KM"),
    ("ASCII_REAL", 103, 14, "F14.6", "N/A"),
    ("ASCII_REAL", 117, 11, "F11.6", "N/A"),
    ("ASCII_REAL", 128, 11, "F11.6", "N/A"),
)


class Rejected(ValueError):
    """Reject the entire batch. Exceptions never include restricted field data."""


def _require(condition, code):
    if not condition:
        raise Rejected(code)


def _hash(data):
    return sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) and value != "0"*64


@dataclass(frozen=True, slots=True)
class Key:
    day: str
    row: int  # one-based data record after the header
    utc: str
    east_udeg: int
    north_udeg: int


@dataclass(frozen=True, slots=True)
class Source:
    day: str
    product_id: str
    nbytes: int
    table_sha256: str
    header_sha256: str


@dataclass(frozen=True, slots=True)
class Release:
    """Issued by a trusted, independent scoring layer after a durable one-time claim."""
    task: str
    frame: str
    reference_radius_m: int
    prediction_unit: str
    keys_sha256: str
    plan_sha256: str
    predictions_sha256: str
    witness_sha256: str
    claim_sha256: str
    expected_sources: tuple[Source, ...]
    requested: tuple[tuple[str, int], ...]  # exactly the precommitted scoring subset


@dataclass(frozen=True, slots=True)
class DayPacket:
    observed: Source  # measured by the upstream custodian, not copied from the plan
    label: bytes
    header: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class Record:
    day: str
    row: int
    offset: int  # absolute zero-based offset in this daily product
    data: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class Observation:
    key: Key
    elevation_m: int | None = field(repr=False)
    axis_to_radial_deg: float | None = field(repr=False)  # unsigned
    issues: tuple[str, ...]
    # These labels do not declare any per-record quality or attitude flags.
    instrument_flag: None = None


def _label_fields(section):
    # Deliberately restricted to these pinned labels, not a general PDS parser.
    return {k: v.strip().strip('"') for k, v in re.findall(
        r'(?m)^[ \t]*([\w^]+)[ \t]*=[ \t]*([^\r\n]*)', section)}


def validate_label(day, label):
    """Return the number of DATA rows. Reject any unreviewed product or revision."""
    spec = next((s for s in _DAYS if s[0] == day), None)
    _require(spec is not None and type(day) is str and type(label) is bytes and label.isascii(), "label_identity")
    _, rows, _, _, expected = spec
    body = label.decode("ascii")
    before, *columns = re.split(r"(?m)^[ \t]*OBJECT[ \t]*=[ \t]*COLUMN[ \t]*\r?$", body)
    meta = _label_fields(before)
    product = "LALT_LGT_TS_"+day
    identity = {"PDS_VERSION_ID": "PDS3", "RECORD_TYPE": "FIXED_LENGTH",
                "MISSION_NAME": "SELENE", "INSTRUMENT_ID": "LALT", "TARGET_NAME": "MOON",
                "DATA_SET_ID": "SLN-L-LALT-4-TOPO-LGT-TS-V2.0", "PRODUCT_VERSION_ID": "2.0",
                "FILE_NAME": product+".TAB", "PRODUCT_ID": product,
                "^HEADER": f'("{product}.TAB", 1 <BYTES>)', "^TABLE": f'("{product}.TAB", 163 <BYTES>)',
                "RECORD_BYTES": "162", "BYTES": "162", "HEADER_TYPE": "TEXT",
                "ROW_BYTES": "162", "ROWS": str(rows), "FILE_RECORDS": str(rows+1),
                "COLUMNS": "13", "INTERCHANGE_FORMAT": "ASCII"}
    _require(all(meta.get(k) == v for k, v in identity.items()), "label_layout")
    _require(all(token in before for token in ("1737.4 km", "DE421", "Mean Earth/Polar Axis",
                                               "UTC (transmit time)")), "label_reference")
    fields = [_label_fields(c) for c in columns]
    by_name = {f.get("NAME"): f for f in fields}
    _require(len(columns) == len(by_name) == 13, "label_column_count")
    for name, spec in zip(FIELDS, _SCHEMA, strict=True):
        f = by_name.get(name, {})
        values = tuple(f.get(k) for k in ("DATA_TYPE", "START_BYTE", "BYTES", "FORMAT", "UNIT"))
        _require(values == tuple(map(str, spec)), "label_units_or_columns")
    _require(by_name["LONGITUDE"].get("POSITIVE_LONGITUDE_DIRECTION") == "EAST", "label_east")
    _require(_hash(label) == expected, "label_sha256")
    return rows


def _check_keys(keys):
    _require(type(keys) is tuple and len(keys) == 154, "incomplete_index")
    expected = [(d, r) for d, _, a, b, _ in _DAYS for r in range(a, b+1)]
    lines = []
    for k, addr in zip(keys, expected, strict=True):
        _require(type(k) is Key and type(k.day) is str and type(k.utc) is str and
                 all(type(n) is int for n in (k.row, k.east_udeg, k.north_udeg)), "key_types")
        _require((k.day, k.row) == addr and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}", k.utc),
            "index_address_or_time")
        try:
            dt = datetime.fromisoformat(k.utc)
        except ValueError:
            raise Rejected("invalid_utc") from None
        _require(dt.strftime("%Y%m%d") == k.day and 0 <= k.east_udeg < 360_000_000
                 and abs(k.north_udeg) <= 90_000_000, "index_date_or_coordinates")
        lines.append(f"{k.day},{k.row},{k.utc},{k.east_udeg},{k.north_udeg}\n")
    order = json.dumps([(k.day, k.row) for k in keys], separators=(",", ":")).encode("ascii")
    _require(_hash(order) == ORDER_SHA256 and _hash("".join(lines).encode("ascii")) == KEYS_SHA256,
             "public_key_digest")


def public_keys(columns):
    """Build the exact roster from the 5 permitted strings date,row,utc,lon_E,lat_N."""
    def micro(s):
        _require(re.fullmatch(r"-?[0-9]{1,3}\.[0-9]{1,6}", s), "index_precision")
        a, b = s.lstrip("-").split(".")
        return (-1 if s.startswith("-") else 1)*int(a+b.ljust(6, "0"))

    keys = []
    for x in columns:
        _require(type(x) in (tuple, list) and len(x) == 5 and all(type(v) is str for v in x)
                 and re.fullmatch(r"[1-9][0-9]{0,4}", x[1]), "index_columns")
        keys.append(Key(x[0], int(x[1]), x[2], micro(x[3]), micro(x[4])))
    result = tuple(keys)
    _check_keys(result)
    return result


def _check_sources(receipt, packets):
    _require(type(receipt) is Release and receipt.task == "E007" and receipt.keys_sha256 == KEYS_SHA256,
             "wrong_release")
    _require(receipt.frame == FRAME and type(receipt.reference_radius_m) is int
             and receipt.reference_radius_m == REFERENCE_RADIUS_M and receipt.prediction_unit == "m",
             "prediction_datum_or_units")
    marks = (receipt.plan_sha256, receipt.predictions_sha256, receipt.witness_sha256, receipt.claim_sha256)
    _require(all(_digest(x) for x in marks), "missing_receipt")
    exp = receipt.expected_sources
    _require(type(exp) is tuple and len(exp) == len(_DAYS), "source_count")
    for src, (day, total, *_) in zip(exp, _DAYS, strict=True):
        _require(type(src) is Source and src.day == day and src.product_id == "LALT_LGT_TS_"+day
                 and type(src.nbytes) is int and src.nbytes == WIDTH*(total+1)
                 and _digest(src.table_sha256) and _digest(src.header_sha256), "source_manifest")
    _require(len({s.table_sha256 for s in exp}) == len(exp), "duplicate_source")
    target = receipt.requested
    _require(type(target) is tuple and 0 < len(target) <= 154 and all(
        type(a) is tuple and len(a) == 2 and type(a[0]) is str and type(a[1]) is int for a in target),
        "request_types")
    selected = set(target)
    ordered = tuple((d, r) for d, _, a, b, _ in _DAYS for r in range(a, b+1) if (d, r) in selected)
    _require(ordered == target, "request_order_or_duplicates")
    days = {day for day, _ in selected}
    active = [s for s in exp if s.day in days]
    _require(type(packets) is tuple and len(packets) == len(active), "packet_count")
    for p, src in zip(packets, active, strict=True):
        _require(type(p) is DayPacket and type(p.observed) is Source and type(p.observed.nbytes) is int
                 and p.observed == src, "source_changed")
        validate_label(src.day, p.label)
        h = p.header
        _require(type(h) is bytes and len(h) == WIDTH and h.endswith(b"\r\n") and
                 all(32 <= v <= 126 for v in h[:160]) and re.search(rb"[A-Za-z]", h[:160])
                 and not re.search(rb"[0-9]{4}-[0-9]{2}-[0-9]{2}T", h)
                 and _hash(h) == src.header_sha256, "unapproved_header")
    return selected


def _fixed(field, digits):
    """Exact fixed decimal with optional sign and ASCII space padding."""
    x = field.strip(b" ")
    _require(re.fullmatch(rb"[+-]?[0-9]*\.[0-9]{%d}" % digits, x), "invalid_fixed_decimal")
    return int(x.replace(b".", b""))


def _check_record(k, r):
    _require(type(r) is Record and type(r.row) is int and type(r.offset) is int
             and (r.day, r.row) == (k.day, k.row) and r.offset == k.row*WIDTH, "record_address")
    b = r.data
    _require(type(b) is bytes and len(b) == WIDTH and b.endswith(b"\r\n"), "record_width_or_crlf")
    _require(b[10:34].strip(b" ") == k.utc.encode("ascii"), "utc_mismatch")
    _require((_fixed(b[34:46], 6), _fixed(b[46:58], 6)) == (k.east_udeg, k.north_udeg),
             "coordinate_mismatch")


def _quality(k, b):
    issues = []

    def number(field, decimals, name):
        s = field.strip(b" ")
        if not s:
            issues.append(name+"_blank")
            return None
        if s == b"*"*len(s):
            issues.append(name+"_overflow")
            return None
        return _fixed(field, decimals)

    # F9.3 km -> integer metres. This column already denotes elevation, not radius.
    height = number(b[58:67], 3, "elevation")
    if height is not None and abs(height) > 11_000:
        issues.append("outside_planning_band")
    xyz = tuple(number(b[a:z], 6, name) for a, z, name in
                ((102, 116, "dir_x"), (116, 127, "dir_y"), (127, 138, "dir_z")))
    tilt = None
    if None not in xyz:
        d = tuple(x/1_000_000 for x in xyz)
        norm = math.hypot(*d)
        if any(abs(x) > 1 for x in d):
            issues.append("direction_component")
        # At most one last decimal unit per component, allowing truncation.
        if abs(norm-1) > math.sqrt(3)*1e-6:
            issues.append("direction_norm")
        elif all(abs(x) <= 1 for x in d):
            lam, phi = map(math.radians, (k.east_udeg/1e6, k.north_udeg/1e6))
            u = (math.cos(phi)*math.cos(lam), math.cos(phi)*math.sin(lam), math.sin(phi))
            cosine = abs(math.fsum(x*y for x, y in zip(u, d, strict=True)))/norm
            tilt = math.degrees(math.acos(min(cosine, 1.)))
    return Observation(k, height, tilt, tuple(issues))


def decode_batch(receipt, keys, packets, records):
    """Validate the full roster and every requested key *before* decoding any science fields.

    Return the original 154-key denominator. No default request list and no retries.
    The caller must verify all evidence and isolate raw products outside this module.
    """
    _check_keys(keys)
    selected = _check_sources(receipt, packets)
    _require(type(records) is tuple and len(records) == len(selected), "record_count")
    targets = [k for k in keys if (k.day, k.row) in selected]
    for k, r in zip(targets, records, strict=True):
        _check_record(k, r)
    it = iter(records)
    return tuple(_quality(k, next(it).data) if (k.day, k.row) in selected
                 else Observation(k, None, None, ("not_requested",)) for k in keys)
