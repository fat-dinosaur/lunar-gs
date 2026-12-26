"""Only public point identities and coordinates. Every input height is invented."""

import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

from track_sensitivity import sensitivity


def example():
    tree = Path(__file__).resolve().parents[2]
    key = "de4c0654254f7aaa1bbd828ff9665ceb62f0b948:04_月球数据/lalt_orbit/track_windows.csv"
    blob = "d1ca3de0f2d9cbae5b7909edaf9e9dfdcdfd73ee"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tree), *args]).decode("utf8")

    if git("rev-parse", "--verify", key).strip() != blob:
        raise ValueError("unexpected public geometry")
    lines = git("show", key).splitlines()
    if lines[0].split(",")[:5] != ["date", "row", "utc", "lon_E", "lat_N"]:
        raise ValueError("unexpected fields")
    records = []
    for i, line in enumerate(lines[1:]):
        day, row, _, lon, lat, _ = line.split(",", 5)
        y = 12 * math.sin(0.23 * i)
        records.append(
            dict(
                day=day,
                row=int(row),
                lat=float(lat),
                lon=float(lon),
                reference=round(y, 4),
                gs=round(y + 0.4 + 0.1 * math.cos(0.8 * i), 4),
                inverse=round(y - 0.6 + 0.35 * math.sin(0.4 * i), 4),
                stereo=round(y + 0.2 - 0.4 * math.cos(0.1 * i), 4),
                prior=round(y - 0.3 + 0.5 * math.sin(0.11 * i), 4),
                joint=round(y + 0.15 * math.cos(i), 4),
            )
        )
    # Artificial edge flags only. Upstream supplies the real eligibility mask.
    for i, p in enumerate(records):
        p["edge_ok"] = i + 1 < len(records) and p["day"] == records[i + 1]["day"] and i % 17 != 5
    return records


if __name__ == "__main__":
    start = perf_counter()
    report = sensitivity(example())
    text = json.dumps(report, allow_nan=False)
    main = report["comparisons"]["inverse"]
    print("SYNTHETIC HEIGHTS ONLY")
    print(json.dumps({metric: group["equal_pass"] for metric, group in main.items()}, indent=2))
    print(f"{len(text)} JSON bytes, {perf_counter()-start:.3f} s")
