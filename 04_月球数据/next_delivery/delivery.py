"""One in-memory E014 batch. Authorization and durable consumption belong to the caller."""
from hashlib import sha256
import struct

from .registry import load_public, need

_WINDOWS, _SPOTS, _EDGES = load_public()


def extract(packets, eligible):
    """Return only original-order, per-window relative integer millimeters or missing reasons."""
    need(type(packets) is dict and type(eligible) is dict, "mapping_type")
    blocks, mask = packets.copy(), eligible.copy()
    need(all(type(k) is str and type(v) is bool for k, v in mask.items())
         and mask.keys() == {p.key for p in _SPOTS}, "eligibility")
    need(all(type(k) is str and type(v) is bytes for k, v in blocks.items())
         and blocks.keys() == {w[0] for w in _WINDOWS}, "window_set")

    # Pass 1: no decoding of any kind until the entire packet set matches.
    for name, size, token in _WINDOWS:
        raw = blocks[name]
        need(len(raw) == size and sha256(raw).hexdigest() == token, "packet_integrity")

    # Pass 2 includes ineligible keys. A mismatch anywhere prevents every radius read.
    for p in _SPOTS:
        raw = blocks[p.window]
        pos = p.base + 40*p.slot
        need(struct.unpack_from("<iI", raw, p.base) == (p.met, p.tick), "clock_identity")
        lon, lat = struct.unpack_from("<ii", raw, pos)
        need(lon != -(2**31) and lon % 3_600_000_000 == p.lon and lat == p.lat, "position_identity")
        need(struct.unpack_from("<I", raw, pos+36) == (p.flag,) and
             struct.unpack_from("<H", raw, p.base+240) == (p.angle,), "quality_identity")

    # Only eligible keys. All computations stay in Python integer millimeters.
    zeros, values, rows = {}, [], []
    for p in _SPOTS:
        value, relative, reason = None, None, "prediction_missing"
        if mask[p.key]:
            r, = struct.unpack_from("<i", blocks[p.window], p.base+40*p.slot+8)
            if r <= 0:
                reason = "radius_missing" if r == -1 else "radius_nonpositive"
            else:
                value, reason = r, ""
                relative = r - zeros.setdefault(p.window, r)
        values.append(value)
        rows.append(dict(window=p.window, local_id=p.key, relative_mm=relative, reason=reason))

    # Both types of directed B-A edge. Missing endpoints never imply a zero difference.
    for i, j in _EDGES:
        a, b = rows[i]["relative_mm"], rows[j]["relative_mm"]
        if values[i] is None or values[j] is None:
            need((a is None) == (values[i] is None) and (b is None) == (values[j] is None),
                 "missing_endpoint")
        else:
            need(b-a == values[j]-values[i], "edge_invariant")
    return rows
