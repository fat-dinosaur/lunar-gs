"""Post-seal primitive for an already verified single frame. Never used by the archive workflow.

No file handles, iterators, network, output, quality inference or range decoding. The caller
enforces prediction sealing, exact archive digests and membership of the nominated key.
Only synthetic frames are permitted during the acquisition phase.
"""
import struct


def read_radius_mm(record: bytes, *, spot: int) -> int:
    """Return the single signed RADIUS_i in mm. Stop on malformed or missing data."""
    if type(record) is not bytes or len(record)!=256:
        raise ValueError("one immutable 256-byte record required")
    if type(spot) is not int or not 1<=spot<=5:
        raise ValueError("spot must be 1..5")
    radius, = struct.unpack_from("<i",record,40*spot+8)
    if radius==-1:
        raise ValueError("missing RADIUS_i")
    if radius<=0:
        raise ValueError("nonpositive radius")
    return radius
