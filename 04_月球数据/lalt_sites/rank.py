"""Generate or check the pre-shot candidate ranking without reading image data."""
import csv
from io import StringIO
import json
from pathlib import Path
import sys

from fetch import CACHE

DEST = Path(__file__).resolve().parent / "ranking.csv"


def ranking():
    info = json.loads((CACHE/"fine.json").read_bytes())
    result = StringIO()
    out = csv.writer(result, lineterminator="\n")
    out.writerow(("rank", "name", "center_lon_E", "center_lat_N", "isolation_km",
                  "nac_ids", "utc_dates", "incidence_deg", "orbits", "joined",
                  "inner_km2", "days_over_cut", "days_top3", "lengths_km"))
    for i, entry in enumerate(info["ranked"], 1):
        views, runs = entry["views"], entry["lines"]
        out.writerow([i, entry["name"], entry["lon"], entry["lat"], round(entry["isolation_km"], 2),
                      " ".join(entry["ids"]), " ".join(p["date"][:10] for p in views),
                      " ".join(str(p["incidence"]) for p in views),
                      " ".join(str(p["orbit"]) for p in views), entry["joined"],
                      round(entry["area"], 2), sum(t["km"] >= 19.25 for t in runs),
                      " ".join(t["date"] for t in runs[:3]),
                      " ".join(f'{t["km"]:.3f}' for t in runs[:3])])
    return result.getvalue()


if __name__ == "__main__":
    text = ranking()
    if "--create" in sys.argv:
        with DEST.open("x", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        assert DEST.read_text(encoding="utf-8") == text
        print("verified", DEST.name)
