"""Derive development coordinates without loading imagery, terrain or SPICE."""
import csv
import io
import json
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"plan.json").read_text(encoding="utf8"))


def centres():
    t, p = map(radians, PLAN["reference_lon_lat_deg"])
    r = PLAN["reference_radius_m"]
    result = []
    for s in PLAN["south_m"]:
        for e in PLAN["east_m"]:
            rho = r*cos(p)+s*sin(p)
            x, y = rho*cos(t)-e*sin(t), rho*sin(t)+e*cos(t)
            z = r*sin(p)-s*cos(p)
            result.append(dict(id=f"GB{len(result)+1:02d}", east_m=e, south_m=s,
                               lon_deg=round(degrees(atan2(y, x)), 11),
                               lat_deg=round(degrees(atan2(z, hypot(x, y))), 11)))
    return result


def as_csv():
    buf = io.StringIO()
    data = centres()
    writer = csv.DictWriter(buf, data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return buf.getvalue().encode()


if __name__ == "__main__":
    target = HERE/"centres.csv"
    if not target.exists():
        target.write_bytes(as_csv())
    if target.read_bytes() != as_csv():
        raise ValueError("frozen centres changed")
