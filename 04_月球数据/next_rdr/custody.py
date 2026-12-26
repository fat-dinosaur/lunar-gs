"""E014 offline contract. No network, filesystem, scientific columns or fallback search."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from math import degrees
import struct

HZ = 1 << 32
TURN = 3_600_000_000
FRAME = 256


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def e7(value):
    exact = Fraction(Decimal(value)) * 10**7
    need(exact.denominator == 1, "angular precision")
    return exact.numerator


@dataclass(frozen=True)
class Point:
    site: str
    orbit: int
    ordinal: int
    utc: datetime
    met: int
    tick: int
    spot: int
    lon_e7: int
    lat_e7: int
    flag: int
    off_deg: float

    @property
    def clock(self):
        return self.met * HZ + self.tick

    @property
    def key(self):
        return self.orbit, self.met, self.tick, self.spot


@dataclass(frozen=True)
class Window:
    site: str
    orbit: int
    first_ordinal: int
    count: int
    points: tuple[Point, ...]


@dataclass(frozen=True)
class Match:
    point: Point
    record: int
    flag_u32: int
    off_u16: int


@dataclass(frozen=True)
class Span:
    orbit: int
    product: str
    rows: int
    first: int   # one-based, inclusive
    last: int

    def __post_init__(self):
        need(all(type(x) is int for x in (self.orbit, self.rows, self.first, self.last))
             and self.orbit > 0 and 1 <= self.first <= self.last <= self.rows
             and self.count < self.rows and self.count <= 2200, "record bounds")

    @property
    def count(self):
        return self.last - self.first + 1

    @property
    def byte_range(self):
        return (self.first - 1) * FRAME, self.last * FRAME - 1


def frames(windows):
    """Validate the complete nomination. A firing belongs to exactly one site."""
    groups, sites, keys, ids = defaultdict(list), set(), set(), {}
    need(windows, "empty nomination")
    for w in windows:
        need(w.site and w.site not in sites and type(w.orbit) is int and w.orbit > 0
             and type(w.first_ordinal) is int and w.first_ordinal >= 0
             and type(w.count) is int and 1 <= w.count <= 3, "site or window")
        sites.add(w.site)
        expected = set(range(w.first_ordinal, w.first_ordinal + w.count))
        need({p.ordinal for p in w.points} == expected, "missing or extra firing")
        for p in w.points:
            need(all(type(x) is int for x in (p.orbit, p.ordinal, p.met, p.tick, p.spot,
                                              p.lon_e7, p.lat_e7, p.flag)), "integer field")
            need(p.site == w.site and p.orbit == w.orbit and 1 <= p.spot <= 5
                 and 0 <= p.met < 2**31 and 0 <= p.tick < HZ and p.key not in keys,
                 "point identity")
            need(0 <= p.lon_e7 < TURN and abs(p.lat_e7) <= TURN // 4 and p.flag == 0
                 and 0 <= p.off_deg <= 2 and p.utc.tzinfo is None, "GDS metadata")
            keys.add(p.key)
            ident = p.site, p.clock, p.utc, p.off_deg
            need(ids.setdefault((p.orbit, p.ordinal), ident) == ident, "split ordinal")
            groups[p.orbit, p.clock].append(p)

    previous = {}
    result = {}
    for (o, clock), pts in sorted(groups.items()):
        p = pts[0]
        need(len(pts) >= 2 and all(q.ordinal == p.ordinal for q in pts), "split clock or singleton")
        if o in previous:
            a = previous[o]
            need(p.ordinal > a.ordinal and p.utc > a.utc, "time order")
            if p.site == a.site:
                need(p.ordinal == a.ordinal + 1 and
                     30 * HZ <= (clock - a.clock) * 1000 <= 45 * HZ, "frame cadence")
        previous[o] = p
        result.setdefault(o, {})[clock] = tuple(sorted(pts, key=lambda q: q.spot))
    return result


def read_exact(stream, n):
    need(n >= 0, "negative read")
    if not n:
        return b""
    value = stream.read(n)
    need(len(value) == n, "short frame")
    return value


def project(stream, span, windows):
    """Decode target clocks in order. Discard all intervening bytes uninterpreted."""
    targets = frames(windows)
    need(targets.keys() == {span.orbit}, "wrong pass")
    expected = iter(targets[span.orbit].items())
    pending = next(expected)
    found, prior, prev_clock = [], {}, -1
    for record in range(span.first, span.last + 1):
        met, tick = struct.unpack("<iI", read_exact(stream, 8))
        clock = met * HZ + tick
        need(clock > prev_clock, "out of order or duplicate clock")
        prev_clock = clock
        need(pending is None or clock <= pending[0], "missing nominated firing")
        if pending is None or clock != pending[0]:
            read_exact(stream, FRAME - 8)
            continue

        pts = pending[1]
        site = pts[0].site
        need(site not in prior or prior[site] + 1 == record, "nonconsecutive records")
        prior[site] = record
        pos = 8
        flags = []
        for p in pts:
            start = 40 * p.spot
            read_exact(stream, start - pos)
            lon, lat = struct.unpack("<ii", read_exact(stream, 8))
            need(lon != -(2**31) and lon % TURN == p.lon_e7 and lat == p.lat_e7,
                 "coordinate identity")
            read_exact(stream, 28)
            flag, = struct.unpack("<I", read_exact(stream, 4))
            need(not flag & 0x4FF, "quality or TDC")
            flags.append(flag)
            pos = start + 40
        read_exact(stream, 240 - pos)
        angle, = struct.unpack("<H", read_exact(stream, 2))
        deg = degrees(angle / 20000)
        need(deg <= 2 and abs(pts[0].off_deg - deg) <= .000501, "off-nadir")
        read_exact(stream, FRAME - 242)
        found.extend(Match(p, record, f, angle) for p, f in zip(pts, flags, strict=True))
        pending = next(expected, None)
    need(pending is None, "incomplete projection")
    need(stream.read(1) == b"", "trailing bytes")
    return tuple(found)


def seal_plan(windows, scans, matches):
    """Total bijection before issuing any individual storage span."""
    grouped = frames(windows)
    need(scans.keys() == grouped.keys(), "orbit set")
    by_key = {m.point.key: m for m in matches}
    need(len(by_key) == len(matches) == sum(len(w.points) for w in windows), "key count")
    plan = {}
    for orbit, fs in grouped.items():
        span = scans[orbit]
        last = 0
        for pts in fs.values():
            for p in pts:
                m = by_key.get(p.key)
                need(m and m.point == p and type(m.record) is int and span.orbit == orbit
                     and span.first <= m.record <= span.last, "wrong key or range")
                need(type(m.flag_u32) is int and 0 <= m.flag_u32 < HZ and not m.flag_u32 & 0x4FF
                     and type(m.off_u16) is int and 0 <= m.off_u16 <= 65535
                     and degrees(m.off_u16 / 20000) <= 2
                     and abs(degrees(m.off_u16 / 20000) - p.off_deg) <= .000501, "quality")
            first = by_key[pts[0].key]
            need(first.record > last and all((by_key[p.key].record, by_key[p.key].off_u16)
                 == (first.record, first.off_u16) for p in pts), "record order or split")
            last = first.record
    for w in windows:
        records = {by_key[p.key].record for p in w.points}
        a, b = min(records), max(records)
        need(len(records) == b - a + 1 == w.count, "actual continuity")
        span = scans[w.orbit]
        plan[w.site] = Span(w.orbit, span.product, span.rows, a, b)
    return plan


def receipt(blob, window, span, admitted):
    """Check a single opaque window against its prior admission before hashing."""
    from io import BytesIO
    need(type(blob) is bytes and len(blob) == FRAME * span.count
         and span.count == window.count <= 3, "storage length")
    got = project(BytesIO(blob), span, (window,))
    need(got == tuple(admitted), "changed projection")
    return sha256(blob).hexdigest()
