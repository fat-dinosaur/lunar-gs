"""Compare independent point estimates only after both solutions have been frozen."""
import math


def compare(sparse, height_m, line_delta_px):
    """Require the same lon/lat, radial datum, strip order, and camera-0 time anchor.

    Inputs height_m and line_delta_px denote the other estimate. No reference data,
    optimizer or merging. A conflict does not identify which solver is wrong.
    """
    if sparse["status"] != "ok" or len(sparse["candidates"]) != 1:
        return dict(status="sparse_unavailable")
    if (height_m is None or line_delta_px is None or not math.isfinite(height_m)
            or not math.isfinite(line_delta_px)):
        return dict(status="other_unavailable")
    candidate = sparse["candidates"][0]
    dh = candidate["height_m"]-float(height_m)
    dl = candidate["line_delta_px"]-float(line_delta_px)
    return dict(status="conflict" if abs(dh) > 30 or abs(dl) > 1.5 else "within_limits",
                height_diff_m=dh, line_diff_px=dl)
