"""In-memory diagnostics only. No streams, paths, full records, or permissions."""
from collections import defaultdict
from dataclasses import dataclass, field

from .catalog import DAYS


@dataclass(frozen=True, slots=True)
class CounterColumn:
    """All data rows in original order. Exactly [0:10] per row, header excluded."""
    product_id: str
    values: tuple[bytes, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Segment:
    """Jointly certified, one-based inclusive TI spans. Never inferred by a row offset."""
    ts_first: int
    ts_last: int
    rd_first: int
    rd_last: int


@dataclass(frozen=True, slots=True)
class Link:
    day: str
    ts_row: int
    segment: int | None
    ti: int | None
    rd_row: int | None
    issue: str | None


@dataclass(frozen=True, slots=True)
class Alignment:
    links: tuple[Link, ...]
    notices: tuple[str, ...]

    @property
    def requested_rd(self):
        """Only these addressed rows need status slices, subject to the outer release."""
        return tuple((x.day, x.rd_row) for x in self.links if x.rd_row is not None)


@dataclass(frozen=True, slots=True)
class StatusBytes:
    day: str
    rd_row: int
    ti: bytes = field(repr=False)       # [0:10] again, to bind this request
    codes: bytes = field(repr=False)    # [55:67] only, from the same RD record


@dataclass(frozen=True, slots=True)
class Pulse:
    link: Link
    codes: bytes | None = field(repr=False)
    threshold: str | None
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Pair:
    day: str
    ts_left: int
    ts_right: int
    status_ok: bool | None
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Report:
    pulses: tuple[Pulse, ...]
    pairs: tuple[Pair, ...]
    notices: tuple[str, ...]


def _ti(raw):
    if type(raw) is not bytes or len(raw) != 10:
        return None
    val = raw.strip(b" ")
    return int(val) if val.isdigit() else None


def _partition(spans, spec):
    if type(spans) is not tuple or not spans:
        return False
    a = b = 1
    for s in spans:
        if type(s) is not Segment or any(type(getattr(s, f)) is not int for f in Segment.__slots__):
            return False
        if not (a == s.ts_first <= s.ts_last <= spec.ts_rows and
                b == s.rd_first <= s.rd_last <= spec.rd_rows):
            return False
        a, b = s.ts_last+1, s.rd_last+1
    return a == spec.ts_rows+1 and b == spec.rd_rows+1


def _index(column, first, last, source):
    # A malformed value could hide a duplicate anywhere in this segment.
    index, prev, bad = {}, None, set()
    duplicate = False
    for i in range(first, last+1):
        ti = _ti(column.values[i-1])
        if ti is None:
            bad.add(source+"_malformed_ti")
            continue
        if prev is not None and ti < prev:
            bad.add(source+"_unresolved_reset")
        if ti in index:
            index[ti] = None
            duplicate = True
        else:
            index[ti] = i
        prev = ti
    return index, sorted(bad), duplicate


def align(day: str, ts: CounterColumn | None, rd: CounterColumn | None,
          segments: tuple[Segment, ...]) -> Alignment:
    """Match all predeclared E007 sites in one day using only the two TI columns.

    The custodian must verify the product hashes, counter partitions and original
    order. Empty segments means not certified. Never supply guessed boundaries.
    """
    if type(day) is not str or day not in DAYS:
        raise ValueError("unregistered_day")
    spec = DAYS[day]
    targets = range(spec.first, spec.last+1)

    def unknown(reason):
        return Alignment(tuple(Link(day, r, None, None, None, reason) for r in targets), (reason,))

    for obj, prefix, n, tag in ((ts, "LALT_LGT_TS_", spec.ts_rows, "ts"), (rd, "LALT_RD_", spec.rd_rows, "rd")):
        if obj is None:
            return unknown(tag+"_missing")
        if type(obj) is not CounterColumn or obj.product_id != prefix+day:
            return unknown(tag+"_identity")
        if type(obj.values) is not tuple or len(obj.values) != n:
            return unknown(tag+"_incomplete")
    if not _partition(segments, spec):
        return unknown("segments_unverified")

    links, notes = [], []
    for j, s in enumerate(segments, 1):
        first, last = max(spec.first, s.ts_first), min(spec.last, s.ts_last)
        if first > last:
            continue
        t, terr, tdup = _index(ts, s.ts_first, s.ts_last, "ts")
        d, derr, ddup = _index(rd, s.rd_first, s.rd_last, "rd")
        for code in terr+derr+(["ts_duplicate_ti"] if tdup else [])+(["rd_duplicate_ti"] if ddup else []):
            notes.append(f"segment_{j}_{code}")
        for row in range(first, last+1):
            ti = _ti(ts.values[row-1])
            if terr or derr:
                reason = "segment_uncertain"
            elif t[ti] is None:
                reason = "ts_duplicate_ti"
            elif ti not in d:
                reason = "rd_no_match"
            elif d[ti] is None:
                reason = "rd_duplicate_ti"
            else:
                reason = None
            links.append(Link(day, row, j, ti, d[ti] if reason is None else None, reason))
    return Alignment(tuple(links), tuple(notes))


def _pulse(link, entries):
    if link.issue:
        return Pulse(link, None, None, (link.issue,))
    if len(entries) != 1:
        return Pulse(link, None, None, ("status_duplicate" if entries else "status_missing",))
    entry = entries[0]
    if _ti(entry.ti) != link.ti:
        return Pulse(link, None, None, ("status_ti_mismatch",))
    raw = entry.codes
    if type(raw) is not bytes or len(raw) != 12:
        return Pulse(link, None, None, ("status_width",))
    # Strict case-sensitive codes. The labels name no explicit alternative
    # abnormal letters. Never infer their meaning or coerce to a number.
    pps, start, threshold = (raw[i:i+4].strip(b" ") for i in (0, 4, 8))
    issues = []
    if pps != b"NON":
        issues.append("pps_unverified")
    if start != b"NML":
        issues.append("start_unverified")
    if threshold not in (b"LO", b"HI"):
        issues.append("threshold_unverified")
        level = None
    else:
        level = threshold.decode("ascii")
    return Pulse(link, raw, level, tuple(issues))


def _pair(x, y):
    a, b = x.link, y.link
    issues = ["left_"+s for s in x.issues]+["right_"+s for s in y.issues]
    if a.day != b.day or b.ts_row != a.ts_row+1:
        issues.append("not_ts_neighbors")
    if a.segment is None or a.segment != b.segment:
        issues.append("not_same_verified_segment")
    if None not in (a.rd_row, b.rd_row) and b.rd_row != a.rd_row+1:
        issues.append("rd_gap")
    # A known difference disproves equal thresholds within a verified segment.
    # Equal endpoints alone cannot rule out an intervening switch and return.
    changed = (a.day == b.day and b.ts_row == a.ts_row+1 and a.segment is not None
               and a.segment == b.segment and x.threshold is not None and y.threshold is not None
               and x.threshold != y.threshold)
    if changed:
        issues.append("threshold_changed")
    verdict = False if changed else None if issues else True
    return Pair(a.day, a.ts_row, b.ts_row, verdict, tuple(issues))


def diagnose(alignment: Alignment, statuses: tuple[StatusBytes, ...]) -> Report:
    """Report, never filter. Only the links returned by align should be supplied."""
    if type(alignment) is not Alignment or type(statuses) is not tuple:
        raise TypeError("invalid_call")
    by_row = defaultdict(list)
    notes = list(alignment.notices)
    wanted = set(alignment.requested_rd)
    for item in statuses:
        if (type(item) is not StatusBytes or type(item.day) is not str or type(item.rd_row) is not int
                or (item.day, item.rd_row) not in wanted):
            notes.append("unrequested_status")
            continue
        by_row[item.day, item.rd_row].append(item)
    pulses = tuple(_pulse(x, by_row[x.day, x.rd_row]) for x in alignment.links)
    pairs = tuple(_pair(x, y) for x, y in zip(pulses, pulses[1:]))
    return Report(pulses, pairs, tuple(notes))
