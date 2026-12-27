"""Only the frozen public catalogue CSV. No URLs followed or products opened."""
from csv import DictReader
from hashlib import sha256
from io import StringIO
from math import atan2, degrees, hypot, radians, sin, cos, tan
from pathlib import Path
import json


CAT = Path(__file__).resolve().parents[2] / "04_月球数据/independent27/observations.csv"
DIGEST = "984a7bff420ac6ebc32d2f2f3c0bce6e570c3c8a61c7f36df28240008436141a"
GROUPS = {
    "primary": ("M188670665R", "M188684964R", "M1269941255L", "M1269955323L"),
    "backup": ("M143778723L", "M143785506L", "M167363261R", "M167370048R"),
}


def ray(row):
    """Tangent of emission angle times unit east/north bearing."""
    f, g, l, k, e = (radians(float(row[name])) for name in
                     ("CENTER_LAT", "SUB_SC_LAT", "CENTER_LON", "SUB_SC_LON", "EMISSN_ANG"))
    east = cos(g)*sin(k-l)
    north = cos(f)*sin(g)-sin(f)*cos(g)*cos(k-l)
    c = tan(e)/hypot(east, north)
    return c*east, c*north


def pair(i, j):
    x, y = ray(i), ray(j)
    return (x[0]-y[0], x[1]-y[1]), max(float(row[t]) for row in (i, j)
                                       for t in ("PX_WIDTH", "PX_HEIGHT"))


def compute():
    data = CAT.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("catalogue LF digest")
    rows = {r["IMAGE_NAME"]: r for r in DictReader(StringIO(data.decode("utf8")))}
    out = {}
    for label, names in GROUPS.items():
        i, j, k, l = (rows[t] for t in names)
        a, ga = pair(i, j)
        b, gb = pair(k, l)
        A, B = hypot(*a), hypot(*b)
        delta = hypot(a[0]-b[0], a[1]-b[1])
        det = abs(a[0]*b[1]-a[1]*b[0])
        ip = a[0]*b[0]+a[1]*b[1]
        # Stable smaller singular value of the matrix with rows a,b.
        smax = ((A*A+B*B+hypot(A*A-B*B, 2*ip))/2)**0.5
        out[label] = {
            "orbits_A_then_B": [int(rows[n]["ORBIT_NUM"]) for n in names],
            "A_EN": a, "B_EN": b, "A_m_per_px": ga/A, "B_m_per_px": gb/B,
            "axis_deg": degrees(atan2(det, abs(ip))),
            "B_px_per_m": B/gb, "B_px_per_m_null_A_axis": det/(A*gb),
            "both_vector_m_per_m": hypot(A, B),
            "both_worst_unit_gradient_m_per_m": det/smax,
            "common_drift_difference_m_per_m": delta,
            "common_drift_gain": 1/delta,
            "synthetic_common_drift_T_m2": 2*ip-B*B,
        }
    return out


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, allow_nan=False))
