"""Deterministic centre list. No camera, image, orbit or surface input."""
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent


def frozen_csv():
    cfg = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    x, y, z = cfg["anchor_me_m"]
    r, d = math.hypot(x, y, z), math.hypot(x, y)
    east = (-y/d, x/d, 0.)
    south = (x*z/(d*r), y*z/(d*r), -d/r)
    rows = ["id,east_m,south_m,lon_deg,lat_deg,radius_m"]
    for s in cfg["south_m"]:
        for e in cfg["east_m"]:
            a, b, c = (o+e*i+s*j for o, i, j in zip((x, y, z), east, south))
            lon = math.degrees(math.atan2(b, a)) % 360
            lat = math.degrees(math.atan2(c, math.hypot(a, b)))
            rows.append(f"g{len(rows):02d},{e},{s},{lon:.14f},{lat:.14f},{r:.9f}")
    return "\n".join(rows)+"\n"


if __name__ == "__main__":
    import sys
    sys.stdout.write(frozen_csv())
