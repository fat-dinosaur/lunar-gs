"""Check the two locked sites, derive a compact window from location-only records."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point, box, shape

from fetch import CACHE, LOG
from passages import emit
from restricted import DATES, HISTORY, RAW
from screen import DEG


HERE = Path(__file__).resolve().parent


def verify_files():
    transfers = [json.loads(line) for line in LOG.read_text().splitlines()]
    raw = [json.loads(line) for line in HISTORY.read_text().splitlines()]
    checked = 0
    for event in transfers:
        if event["status"] == 200 and event["bytes"] > 0:
            name = event["key"]
            data = CACHE/name
            assert data.stat().st_size == event["bytes"]
            assert sha256(data.read_bytes()).hexdigest() == event["sha256"]
            checked += 1
        else:
            assert event["bytes"] == 0
            assert (event["status"] == 302 or
                    (event["status"] == 200 and event["key"].endswith(".utxy")))
    assert tuple(event["day"] for event in raw) == DATES
    for event in raw:
        path = RAW/event["url"].rsplit("/", 1)[-1]
        assert path.stat().st_size == event["bytes"]
        with path.open("rb") as src:
            import hashlib
            assert hashlib.file_digest(src, "sha256").hexdigest() == event["sha256"]
    assert sum(event["bytes"] for event in transfers+raw) + 13_000_000 <= 285_000_000
    print("metadata responses, archived days", checked, len(raw))


def window():
    records = list(csv.DictReader((CACHE/"utxy.csv").open(encoding="utf-8")))
    sites = json.loads((CACHE/"fine.json").read_bytes())["ranked"]
    frozen = list(csv.DictReader((HERE/"ranking.csv").open(encoding="utf-8")))
    summaries = []
    for rank, left, right in ((1, -5.6, -1.7), (3, -5.2, -2.1)):
        site = sites[rank-1]
        assert site["name"] == frozen[rank-1]["name"]
        assert " ".join(site["ids"]) == frozen[rank-1]["nac_ids"]
        assert frozen[rank-1]["days_top3"].split() == [l["date"] for l in site["lines"][:3]]
        for pid in site["ids"]:
            h = json.loads((CACHE/(pid+".IMG.head.json")).read_bytes())
            assert h["status"] == 200 and h["ranges"] == "bytes"
        region = shape(site["overlap"])
        rectangle = box(left, -12., right, 12.)
        assert region.contains(rectangle)
        scale = DEG*math.cos(math.radians(site["lat"]))
        print(rank, "lon", [site["lon"]+x/scale for x in (left, right)],
              "lat", [site["lat"]+y/DEG for y in (-12., 12.)],
              "whole-window original margin km", rectangle.distance(region.boundary)+0.3)
        for date in frozen[rank-1]["days_top3"].split():
            points = [p for p in records if p["date"] == date and p["rank"] == str(rank)]
            if not points:
                raise ValueError("missing day")
            subset = [p for p in points if rectangle.contains(
                Point(float(p["east_km"]), float(p["north_km"])))]
            assert len(subset) >= 11
            grid = np.array([[float(p["east_km"]), float(p["north_km"])] for p in points])
            order = np.argsort(grid[:, 1])
            e0 = np.interp(0, grid[order, 1], grid[order, 0])
            gaps = np.linalg.norm(np.diff(grid, axis=0), axis=1)
            summaries.append(dict(rank=rank, date=date, east_min_km=left, east_max_km=right,
                                  north_abs_km=12., number=len(subset),
                                  first_row=subset[0]["row"], last_row=subset[-1]["row"],
                                  east_at_center_lat_km=round(e0, 5),
                                  min_point_margin_km=round(min(
                                      float(p["extra_margin_km"]) for p in subset)+0.3, 5),
                                  full_arc_median_spacing_km=round(np.median(gaps), 5)))
    return summaries


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    verify_files()
    emit(HERE/"window.csv", window(), "--create" in sys.argv)
