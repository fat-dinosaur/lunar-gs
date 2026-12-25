"""Live smoke test of original and shifted cameras using frozen development data."""
import argparse
from pathlib import Path

import numpy as np

from freeze_gb import centres
from gb_cache import open_saved
from gb_tiles import PRIMARY, TileRejected, native_from_esu, open_tiles


def verify(local, shared):
    with open_tiles(local, shared=shared) as rd, open_saved(local, shared=shared) as fast:
        middle = centres()[17]
        pos = middle["lon_deg"], middle["lat_deg"]
        p1, x1, m1, _ = rd.read(*pos)
        p0, x0, _, _ = rd.read(*pos, line_mode="raw")
        _, x2, _, _ = fast.read(*pos)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(p1.A, p0.A)
        np.testing.assert_allclose((p1.b-p0.b)[:, 1], m1["line_shifts_px"])
        assert (x1 != x0).any()
        for i in (0, 17):
            key = centres()[i]
            pos = key["lon_deg"], key["lat_deg"]
            p, _, m, d = fast.read(*pos)
            exact10 = rd.project_2010(m["origin_m"])
            assert np.isfinite(exact10).all()
            if i == 17:
                pk, _, _, _ = fast.read_2010(*pos)
                np.testing.assert_allclose(exact10, pk.b, rtol=0, atol=1.e-8)
            else:
                try:
                    fast.read_2010(*pos)
                except TileRejected as exc:
                    assert exc.code == "geometry_limit"
                else:
                    raise AssertionError("GB01 diagnostic should fail its geometry gate")
            try:
                native_from_esu(p, m, d, [0, 0, 15])
            except TileRejected:
                pass
            else:
                raise AssertionError("expected height rejection")
        assert set(rd._img) == set(PRIMARY)
    try:
        rd.read(*pos)
    except RuntimeError:
        print("camera, raw/shifted, cache, diagnostic, limits and closed session passed")
    else:
        raise AssertionError("use after close")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, default=Path("."))
    parser.add_argument("--local", type=Path, default=Path("local"))
    args = parser.parse_args()
    verify(args.local, args.shared)
