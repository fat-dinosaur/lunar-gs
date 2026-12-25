"""Post-evaluation API test only, not included in the registered scores."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relief_adaptive import refine


def run():
    torch.set_num_threads(1)
    n = 97
    y, x = np.mgrid[:n, :n]
    nominal = np.array([[-.3365, -.0024], [.161, .0111]])
    slopes = np.broadcast_to(nominal[:, None, None], (2, n, n, 2)).copy()
    slopes[0, :, :, 0] += .008*(y-48)/48.
    frames = np.array([.42+.105*np.sin(.64*(x-a[:, :, 0])+.23*(y-a[:, :, 1]))
                       + .044*np.cos(.53*y) for a in slopes])
    frames[0, 7:11, 26:32] = np.nan
    z = np.zeros((n, n))
    z[33:38, 17] = np.nan
    w = None
    assert torch.get_num_threads() == 1
    for kind in ("inv", "gs"):
        t0 = time.perf_counter()
        out = refine(torch.from_numpy(frames), z, slopes, gsd_m=2., method=kind, device="cpu")
        dt = time.perf_counter()-t0
        h = out["residual_m"]
        zero = out["weight"] == 0.
        assert h.shape == (97, 97) and np.array_equal(z[zero], h[zero], equal_nan=True)
        assert (np.isnan(z) == np.isnan(h)).all()
        assert np.nanmax(abs(out["delta_m"])) <= 2.5
        if w is None:
            w = out["weight"]
        np.testing.assert_array_equal(w, out["weight"])
        print(kind, h.shape, dt, zero.sum(), np.nanmax(abs(out["delta_m"])))


if __name__ == "__main__":
    run()
