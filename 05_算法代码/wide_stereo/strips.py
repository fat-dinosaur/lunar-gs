"""Read only synthetic pair inputs. A real-data adapter is intentionally separate."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter

from geometry import orbit


@dataclass(frozen=True)
class Strip:
    data: np.ndarray
    top: int
    left: int = 0

    def filtered(self, sigma, high=None):
        """Gaussian lowpass or bandpass. Carry missing support through the full kernel."""
        if sigma <= 0 or (high is not None and high <= sigma):
            raise ValueError("bad filter")
        valid = np.isfinite(self.data)
        a = np.where(valid, self.data, 0.).astype(np.float32)
        def smooth(sd):
            return gaussian_filter(a, sd, mode="constant", truncate=3.0)
        y = smooth(sigma)
        if high:
            y -= smooth(high)
        w = int(3*(high or sigma)+.5)
        ok = minimum_filter(valid, size=2*w+1, mode="constant", cval=0.)
        return Strip(np.where(ok, y, np.nan), self.top, self.left)

    def sample(self, uv, bias=0.):
        """Subpixel bilinear sample; bias in raw lines, in observed-minus-nominal sign."""
        x, y = uv
        return map_coordinates(self.data, np.broadcast_arrays(y+bias-self.top, x-self.left),
                               order=1, mode="constant", cval=np.nan, prefilter=False)

    def crop(self, sample, line, half_width=192, half_height=164):
        if not np.isfinite([sample, line]).all():
            raise ValueError("invalid crop")
        i = int(np.round(line)) - self.top
        j = int(np.round(sample)) - self.left
        y0, y1 = max(0, i-half_height), min(self.data.shape[0], i+half_height+1)
        x0, x1 = max(0, j-half_width), min(self.data.shape[1], j+half_width+1)
        if y1 <= y0 or x1 <= x0:
            raise ValueError("empty crop")
        return Strip(self.data[y0:y1, x0:x1], self.top+y0, self.left+x0)


def artificial(path):
    """Numeric inputs only. Truth files or injected metadata trigger an error."""
    path = Path(path)
    if path.name != "image.npz":
        raise ValueError("unexpected input name")
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != {"if_image", "pid", "line0", "lon_E", "lat_N"}:
            raise ValueError("unexpected input keys")
        data = raw["if_image"]
        if data.shape != (2, 400, 5064) or tuple(raw["pid"]) != tuple(orbit.PIDS):
            raise ValueError("synthetic image layout")
        if raw["line0"].shape != (2,) or raw["line0"].dtype.kind not in "iu":
            raise ValueError("synthetic rows")
        return float(raw["lon_E"]), float(raw["lat_N"]), tuple(
            Strip(np.asarray(d, dtype=np.float32), int(r)) for d, r in zip(data, raw["line0"]))
