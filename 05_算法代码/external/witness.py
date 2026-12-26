"""Independent sparse route: corroborate or challenge a sweep, never rescue a loss."""
import sys
import numpy as np

from model import DATA

sys.path.insert(0, str(DATA/"wide_transfer"))
from wide_coarse import coarse  # noqa: E402


def sparse(cams, lon, lat, strips, chosen):
    if any(s.left != 0 for s in strips):
        raise ValueError("sparse requires full columns")
    r = coarse(cams, lon, lat, np.stack([st.data for st in strips]),
               np.asarray([st.top for st in strips]))
    obj = dict(status=r["status"], comparison="unavailable",
               height_m=None, bias_px=None, support=0)
    if r["status"] == "ok":
        p, = r["candidates"]
        obj.update(height_m=float(p["height_m"]), bias_px=float(p["line_delta_px"]),
                   support=int(p["support"]["n"]))
        if not np.isfinite([obj["height_m"], obj["bias_px"]]).all():
            raise ValueError("nonfinite sparse solution")
        if chosen:
            conflict = (abs(obj["height_m"]-chosen["height_m"]) > 30. or
                        abs(obj["bias_px"]-chosen["bias_px"]) > 1.5)
            obj["comparison"] = "conflict" if conflict else "consistent"
    return obj


def independent_route(cams, lon, lat, strips, result):
    check = sparse(cams, lon, lat, strips, result.get("chosen"))
    return {**result, "sparse": check}
