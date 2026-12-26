"""Canary tests use synthetic bytes only."""
import io
import pytest

from restricted import access, fields, iter_points


def mock(marker):
    stamp = b"2008-03-12T12:00:00.123Z"
    return marker*10 + stamp + b"  137.100000" + b"   52.900000" + marker*104


def test_slice_before_decoding():
    row = mock(b"\xff")
    assert len(row) == 162
    assert fields(row) == ("2008-03-12T12:00:00.123Z", 137.1, 52.9)
    assert fields(row) == fields(mock(b"\x00"))


def test_fixed_width_and_no_header_decoding():
    data = b"\xfe"*162 + mock(b"\xfc") + mock(b"\xfd")
    got = list(iter_points(io.BytesIO(data), 2))
    assert got == [(i, "2008-03-12T12:00:00.123Z", 137.1, 52.9) for i in (1, 2)]
    with pytest.raises(ValueError):
        list(iter_points(io.BytesIO(data[:-1]), 2))
    with pytest.raises(ValueError):
        list(iter_points(io.BytesIO(data), 1))


def test_unselected_product_rejected_before_network():
    with pytest.raises(ValueError):
        access("20080311")
