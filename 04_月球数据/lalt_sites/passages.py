"""One pass through six whitelisted time/coordinate projections. Never sample values."""
import csv
from datetime import datetime
from io import StringIO
import json
import math
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, Point, shape

from fetch import CACHE, LOG
from restricted import DATES, HISTORY, RAW, positions
from screen import project


HERE = Path(__file__).resolve().parent


def select(site, rank, arc):
    region = shape(site["overlap"])
    if site["joined"]:
        raise ValueError("unexpected mosaic")
    day = arc["date"]
    path = LineString(arc["endpts"])
    selected = []
    for row, utc, lon, lat in positions(day):
        if abs(lat-site["lat"]) > 3. or abs(lon-site["lon"]) > 3.:
            continue
        x, y = project(site, lon, lat)
        p = Point(x, y)
        if not region.contains(p):
            continue
        seconds = datetime.fromisoformat(utc)
        if seconds.strftime("%Y%m%d") != day:
            raise ValueError("observation not in expected day")
        selected.append(dict(rank=rank, date=day, row=row, utc=utc, lon_E=lon, lat_N=lat,
                             east_km=round(x, 6), north_km=round(y, 6),
                             extra_margin_km=round(p.distance(region.boundary), 6),
                             arc_distance_km=round(p.distance(path), 6)))
    if not selected:
        raise ValueError("no coordinates in buffered pair")
    return selected


def elapsed(a, b):
    return (datetime.fromisoformat(b["utc"])-datetime.fromisoformat(a["utc"])).total_seconds()


def summarize(points):
    # Report all in-region locations. A gap larger than 3 seconds or a row
    # break separates runs. Select the run nearest the locked ODE segment.
    runs = []
    for p in points:
        if (not runs or not 0. < elapsed(runs[-1][-1], p) <= 3.
                or p["row"] != runs[-1][-1]["row"]+1):
            runs.append([])
        runs[-1].append(p)
    best = min(runs, key=lambda group: (np.median([p["arc_distance_km"] for p in group]),
                                        -len(group)))
    steps = [elapsed(a, b) for a, b in zip(best, best[1:])]
    gaps = [math.hypot(b["east_km"]-a["east_km"], b["north_km"]-a["north_km"])
            for a, b in zip(best, best[1:])]
    center = min(best, key=lambda p: abs(p["north_km"]))
    return dict(rank=best[0]["rank"], day=best[0]["date"], seen=len(points), runs=len(runs),
                selected=len(best), first_row=best[0]["row"], last_row=best[-1]["row"],
                start_utc=best[0]["utc"], stop_utc=best[-1]["utc"],
                max_dt_s=max(steps, default=0.), max_gap_km=round(max(gaps, default=0.), 4),
                path_km=round(sum(gaps), 3),
                margin1km=sum(p["extra_margin_km"] >= 0.7 for p in best),
                margin2km=sum(p["extra_margin_km"] >= 1.7 for p in best),
                mid_lon_E=center["lon_E"], mid_lat_N=center["lat_N"],
                mid_row=center["row"], mid_margin_km=round(center["extra_margin_km"]+0.3, 4),
                arc_max_km=round(max(p["arc_distance_km"] for p in best), 4))


def emit(path, rows, create):
    content = StringIO()
    writer = csv.DictWriter(content, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if create:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(content.getvalue())
    elif path.read_text(encoding="utf-8") != content.getvalue():
        raise ValueError("record differs: "+path.name)
    print(path.name, len(rows))


def main():
    data = json.loads((CACHE/"fine.json").read_bytes())["ranked"]
    details, summary = [], []
    for rank in (1, 3):
        site = data[rank-1]
        for line in site["lines"][:3]:
            selected = select(site, rank, line)
            details.extend(selected)
            summary.append(summarize(selected))
    if tuple(r["day"] for r in summary) != DATES:
        raise ValueError("dates differ from the locked list")
    create = "--create" in sys.argv
    emit(CACHE / "utxy.csv", details, create)
    emit(HERE / "passages.csv", summary, create)
    for path in (LOG, HISTORY):
        events = [json.loads(line) for line in path.read_text().splitlines()]
        print(path.name, len(events), sum(r["bytes"] for r in events))


if __name__ == "__main__":
    main()
