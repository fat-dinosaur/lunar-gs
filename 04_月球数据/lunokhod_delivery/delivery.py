"""E008 in-memory delivery. Caller owns sealing, trusted authorization and one-use ledger."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import struct
from typing import NamedTuple

from lunokhod_rdr import score_memory
from .registry import Edge, Plan, Spot, Window, canonical, digest

PLAN_ID = "df8d7d59e89c2bce20a97cea517de515536792e6ae92dd0ea6b7bd20d9434f78"
SCOPE = "E008/v1/219w-612f-1266k/identity+RADIUS_i-only/private-memory"
R0_MM = 1_737_400_000
FLAGS = frozenset({"prediction_missing", "prediction_invalid", "support_incomplete",
                   "upstream_ineligible", "metadata_unverified", "quality_unresolved",
                   "quality_rejected", "registration_failed", "excluded_by_sealed_rule"})


class Seal(NamedTuple):
    predictions_sha256: str
    rules_sha256: str
    implementation_sha256: str
    run_id: str


class Eligibility(NamedTuple):
    key: str
    site: str
    flags: tuple[str, ...]  # Sorted unique; empty means attested eligible under sealed rules.


class PointResult(NamedTuple):
    key: str
    site: str
    height_mm: int | None
    flags: tuple[str, ...]

    def __repr__(self):
        return f"PointResult({self.key}, flags={self.flags!r}, value=private)"


class EdgeResult(NamedTuple):
    edge: Edge
    delta_mm: int | None
    flags_a: tuple[str, ...]
    flags_b: tuple[str, ...]

    def __repr__(self):
        return f"EdgeResult({self.edge.kind}, value=private)"


class Result(NamedTuple):
    stop: str | None
    request_sha256: str | None
    receipt_sha256: str | None
    points: tuple[PointResult, ...]
    edges: tuple[EdgeResult, ...]
    same_complete: bool
    cross_complete: bool

    def __repr__(self):
        return (f"Result(stop={self.stop!r}, points={len(self.points)}, edges={len(self.edges)}, "
                f"same_complete={self.same_complete}, cross_complete={self.cross_complete})")


def _check_seal(seal):
    if (type(seal) is not Seal or
            any(type(v) is not str or not re.fullmatch("[0-9a-f]{64}", v)
                for v in seal[:3]) or type(seal.run_id) is not str or
            not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", seal.run_id)):
        raise ValueError("invalid_seal")


def _rows(spots, rows):
    if type(rows) is not tuple or len(rows) != len(spots):
        raise ValueError("roster_count")
    for p, row in zip(spots, rows, strict=True):
        if (type(row) is not Eligibility or type(row.key) is not str or type(row.site) is not str
                or (row.key, row.site) != (p.key, p.site)):
            raise ValueError("roster_identity")
        if (type(row.flags) is not tuple or
                any(type(f) is not str or f not in FLAGS for f in row.flags) or
                tuple(sorted(set(row.flags))) != row.flags):
            raise ValueError("roster_flags")


def _check_windows(windows, packets):
    """Do not copy individual records or decode even geometry until ALL hashes match."""
    if type(packets) is not tuple or len(packets) != len(windows):
        return "packet_count"
    for w, pair in zip(windows, packets, strict=True):
        if (type(pair) is not tuple or len(pair) != 2 or
                type(pair[0]) is not str or pair[0] != w.name):
            return "packet_identity"
        if type(pair[1]) is not bytes or len(pair[1]) != w.size:
            return "packet_shape"
        if sha256(pair[1]).hexdigest() != w.digest:
            return "packet_digest"
    for w, (_, block) in zip(windows, packets, strict=True):
        for p in w.spots:
            if struct.unpack_from("<iI", block, p.base) != (p.met, p.tick):
                return "clock_identity"
            if struct.unpack_from("<ii", block, p.base + 40*p.spot) != (p.lon_e7, p.lat_e7):
                return "position_identity"
    return None


def _values(windows, packets, rows):
    # Only this path can invoke the locked reader. There is no radius fallback.
    result = []
    roster = iter(rows)
    for w, (_, block) in zip(windows, packets, strict=True):
        for p in w.spots:
            row = next(roster)
            flags = row.flags
            height = None
            if not flags:
                record = block[p.base:p.base+256]
                try:
                    radius = score_memory.read_radius_mm(record, spot=p.spot)
                except ValueError as exc:
                    if exc.args == ("missing RADIUS_i",):
                        flags = ("radius_missing",)
                    elif exc.args == ("nonpositive radius",):
                        flags = ("radius_nonpositive",)
                    else:
                        raise
                else:
                    if type(radius) is not int or not 0 < radius < 2**31:
                        raise ValueError("adapter_contract")
                    height = radius - R0_MM
            result.append(PointResult(p.key, p.site, height, flags))
    return tuple(result)


def _join(points, edges, stop, request_id, receipt_id):
    by_key = {p.key: p for p in points}
    table = []
    complete = {"same": True, "cross": True}
    for e in edges:
        a, b = by_key[e.a], by_key[e.b]
        delta = None
        if a.flags or b.flags:
            complete[e.kind] = False
        else:
            delta = b.height_mm - a.height_mm
        table.append(EdgeResult(e, delta, a.flags, b.flags))
    return Result(stop, request_id, receipt_id, points, tuple(table),
                  complete["same"], complete["cross"])


@dataclass(frozen=True, slots=True)
class Reader:
    plan: Plan

    def __post_init__(self):
        # Hash exactly the same snapshot that gets used, then close over immutable
        # tuples of immutable scalars. No live dictionaries or caller-supplied offsets.
        snapshot = canonical(self.plan)
        if sha256(snapshot).hexdigest() != PLAN_ID:
            raise ValueError("untrusted E008 metadata, do not open source")
        source, windows, edges = json.loads(snapshot)
        frozen = Plan(source, tuple(Window(name, size, sha, tuple(Spot(*p) for p in spots))
                                     for name, size, sha, spots in windows),
                      tuple(Edge(*e) for e in edges))
        object.__setattr__(self, "plan", frozen)

    @property
    def spots(self):
        return tuple(p for w in self.plan.windows for p in w.spots)

    def request(self, seal: Seal, rows: tuple[Eligibility, ...]) -> bytes:
        """Canonical bytes to bind to an external durable receipt. No grant is issued."""
        _check_seal(seal)
        _rows(self.spots, rows)
        return canonical(dict(scope=SCOPE, plan_sha256=digest(self.plan), seal=seal._asdict(),
                              eligibility_sha256=digest(rows), reference_radius_mm=R0_MM,
                              output="private_only", cross="diagnostic", orientation="B-A"))

    def deliver(self, *, seal=None, rows=(), packets=(), receipt=None, verify=None) -> Result:
        """Verify a caller-supplied durable grant before touching packets. Fail closed.

        verify(request_bytes, receipt_bytes) is a trusted, pure integration dependency.
        The caller must verify authorization before even opening the source, and own
        anti-replay, revocation, expiration and persistence outside this pure function.
        """
        request_id = receipt_id = None
        roster_ok = False

        def abort(reason):
            failed = tuple(PointResult(p.key, p.site, None,
                           (rows[i].flags if roster_ok else ()) + (reason,))
                           for i, p in enumerate(self.spots))
            return _join(failed, self.plan.edges, reason, request_id, receipt_id)

        try:
            _rows(self.spots, rows)
            roster_ok = True
            request = self.request(seal, rows)
        except ValueError as exc:
            return abort(str(exc))
        request_id = sha256(request).hexdigest()
        if type(receipt) is not bytes or not receipt or not callable(verify):
            return abort("grant_absent")
        try:
            if verify(request, receipt) is not True:
                return abort("grant_rejected")
        except Exception:
            return abort("grant_error")
        receipt_id = sha256(receipt).hexdigest()
        problem = _check_windows(self.plan.windows, packets)
        if problem:
            return abort(problem)
        try:
            points = _values(self.plan.windows, packets, rows)
        except Exception:
            return abort("adapter_error")
        return _join(points, self.plan.edges, None, request_id, receipt_id)
