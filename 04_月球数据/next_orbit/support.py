"""E014 public geometry only. Standard library. No kernel, site-selection or network IO."""
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

LEVELS_M = tuple(range(-11000, 11001, 250))
CENTER_KEYS = ("site", "orbit", "utc_first", "utc_last", "lon_e_deg", "lat_n_deg")
ORDER = "c65ea74edc8eb0ca4915f8245ac87dfdeab2cbe004cac7b45e27e8410bb76a9a"


@dataclass(frozen=True)
class Window:
    site: str
    orbit: int
    lon_e_deg: float
    lat_n_deg: float
    windows_64_m: tuple[tuple[float, float], ...]
    stable_64: bool
    center_mask_64: str
    box_mask_64: str
    interpolated: str


def supported_nodes(window: Window, *, box=True) -> tuple[int, ...]:
    """Return sampled radial heights in metres. Missing support checks fail closed."""
    mask = window.box_mask_64 if box else window.center_mask_64
    if len(mask) != len(LEVELS_M) or set(mask)-{"0", "1"}:
        raise ValueError(f"{window.site}: unavailable mask ({window.interpolated})")
    return tuple(z for z, bit in zip(LEVELS_M, mask, strict=True) if bit == "1")


def node_runs(window: Window, *, box=True) -> tuple[tuple[int, int], ...]:
    """Consecutive supported 250 m samples, inclusive. No sub-grid visibility inference."""
    blocks = []
    for z in supported_nodes(window, box=box):
        if blocks and blocks[-1][1]+250 == z:
            blocks[-1] = (blocks[-1][0], z)
        else:
            blocks.append((z, z))
    return tuple(blocks)


def read_windows(source=None) -> dict[str, Window]:
    """Read the full table in locked order from a path or text stream, e.g. io.StringIO."""
    if source is None:
        source = Path(__file__).with_name("station_windows.csv")
    if not hasattr(source, "read"):
        with Path(source).open(encoding="utf-8-sig", newline="") as f:
            return read_windows(f)
    rows = list(csv.DictReader(source))
    body = "\n".join("|".join(r[k] for k in CENTER_KEYS) for r in rows).encode("ascii")
    if len(rows) != 436 or hashlib.sha256(body).hexdigest() != ORDER:
        raise ValueError("wrong E014 site order or identities")
    out = {}
    for r in rows:
        ranges = tuple((float(a), float(b)) for a, b in json.loads(r["windows_64_m"]))
        w = Window(r["site"], int(r["orbit"]), float(r["lon_e_deg"]), float(r["lat_n_deg"]),
                   ranges, r["stable_64"] == "1", r["center_mask_64"], r["box_mask_64"], r["interpolated"])
        if (w.site in out or r["stable_64"] not in ("0", "1")
                or any(not (-11000 <= a <= b <= 11000) for a, b in ranges)
                or any(x[1] >= y[0] for x, y in zip(ranges, ranges[1:]))
                or not all(math.isfinite(x) for x in (w.lon_e_deg, w.lat_n_deg))):
            raise ValueError("invalid E014 ranges "+w.site)
        exact = supported_nodes(w, box=False)
        if (exact != tuple(z for z in LEVELS_M if any(a <= z <= b for a, b in ranges))
                or len(exact) != int(r["center_n_64"]) or int(0 in exact) != int(r["center_zero_64"])):
            raise ValueError("center support inconsistency "+w.site)
        if w.interpolated == "checked":
            box = supported_nodes(w)
            if (not set(box) <= set(exact) or len(box) != int(r["box_n_64"])
                    or int(0 in box) != int(r["box_zero_64"])):
                raise ValueError("box support inconsistency "+w.site)
        elif (w.interpolated not in ("no_center_root", "seed_line_interval_incomplete")
              or w.box_mask_64 or r["box_n_64"] or r["box_zero_64"]):
            raise ValueError("ambiguous missing support "+w.site)
        out[w.site] = w
    return out
