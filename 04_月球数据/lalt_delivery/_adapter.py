"""TI/status-only delivery for the independent E007 scoring process."""
from hashlib import sha256
import re

from lalt_flags import DAYS, CounterColumn, Segment, StatusBytes, align, diagnose

_WIDTH = 162
_ORDER = ("20080312", "20080629", "20080326")


class SourceError(ValueError):
    """Wrong batch identity or structure. Never include field contents in errors."""


def _header(table: bytes) -> bool:
    # A single fixed-width ASCII text record, not a decoded data row.
    header = table[:_WIDTH]
    return (header[-2:] == b"\r\n" and all(32 <= c <= 126 for c in header[:-2])
            and re.search(rb"[A-Za-z]", header[:-2]) is not None
            and not re.search(rb"[0-9]{4}-[0-9]{2}-[0-9]{2}T", header[:-2]))


def _ordered(batch, name):
    if type(batch) is not dict or any(type(k) is not str for k in batch) or tuple(batch) != _ORDER:
        raise SourceError(name+"_days")
    values = tuple(batch.values())
    if len(values) != len(_ORDER) or any(type(blob) is not bytes for blob in values):
        raise SourceError(name+"_bytes")
    return values


def _verify(day, ts, rd, label):
    spec = DAYS[day]
    if len(label) != 7079 or sha256(label).hexdigest() != spec.label_sha256:
        raise SourceError(day+"_rd_label")
    if len(rd) != spec.received_bytes or len(rd) != _WIDTH*(1+spec.rd_rows):
        raise SourceError(day+"_rd_size")
    # Sole whole-object operation. TS hash and key verification belong to the caller.
    if sha256(rd).hexdigest() != spec.received_sha256:
        raise SourceError(day+"_rd_sha256")
    if len(ts) != _WIDTH*(1+spec.ts_rows):
        raise SourceError(day+"_ts_size")
    if not _header(rd):
        raise SourceError(day+"_rd_header")
    if not _header(ts):
        raise SourceError(day+"_ts_header")


def _column(product_id, table):
    # Skip the header. No parsing or even slicing of any other data field.
    return CounterColumn(product_id, tuple(table[a:a+10] for a in range(_WIDTH, len(table), _WIDTH)))


def _one_day(day, ts, rd):
    spec = DAYS[day]
    # Test one uninterrupted counter run for the entire day. align checks both
    # TI streams in original order and suppresses all joins on a decrease or
    # malformed TI. Never infer sub-runs or an inter-product row offset.
    span = Segment(1, spec.ts_rows, 1, spec.rd_rows)
    joined = align(day, _column("LALT_LGT_TS_"+day, ts), _column("LALT_RD_"+day, rd), (span,))
    states = []
    for _, row in joined.requested_rd:
        a = row*_WIDTH
        states.append(StatusBytes(day, row, rd[a:a+10], rd[a+55:a+67]))
    return diagnose(joined, tuple(states))


def _notices(local, global_notes):
    # Localized duplicates need not disqualify unrelated hits elsewhere in the day.
    # Include the underlying reason when a whole counter run is uncertain.
    out = list(local)
    if any(x.endswith("segment_uncertain") for x in local):
        out.extend(global_notes)
    return out


def _pulse(item, notes):
    link = item.link
    raw = item.codes
    # Never echo raw, unknown or non-ASCII field contents into the returned report.
    pps = "NON" if raw is not None and raw[:4].strip(b" ") == b"NON" else None
    start = "NML" if raw is not None and raw[4:8].strip(b" ") == b"NML" else None
    return dict(day=link.day, row=link.ts_row, ti=link.ti, rd_row=link.rd_row,
                pps=pps, start_mode=start, threshold=item.threshold,
                notices=_notices(item.issues, notes))


def flags(ts_tables: dict[str, bytes], rd_tables: dict[str, bytes],
          rd_labels: dict[str, bytes]) -> tuple[list[dict], list[dict]]:
    """Return E007 pulse and adjacent-pair diagnostics in the locked 53/53/48 order.

    Invoke only inside the authorized scorer, after TS identity and release checks.
    A status verdict is conditional on the TI-only check, never orbit continuity.
    """
    ts = _ordered(ts_tables, "ts")
    rd = _ordered(rd_tables, "rd")
    labels = _ordered(rd_labels, "rd_labels")
    batch = tuple(zip(_ORDER, ts, rd, labels, strict=True))
    # Reject an invalid late source before extracting any TI or state from any day.
    for day, t, r, label in batch:
        _verify(day, t, r, label)
    pulses, pairs = [], []
    for day, t, r, _ in batch:
        report = _one_day(day, t, r)
        pulses.extend(_pulse(x, report.notices) for x in report.pulses)
        pairs.extend(dict(day=p.day, row=p.ts_left, next_row=p.ts_right,
                          status_ok=p.status_ok, notices=_notices(p.issues, report.notices))
                     for p in report.pairs)
    if (len(pulses), len(pairs)) != (154, 151):
        raise RuntimeError("unexpected E007 denominator")
    return pulses, pairs
