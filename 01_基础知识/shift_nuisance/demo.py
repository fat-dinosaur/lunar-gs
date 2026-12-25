"""SN01 deterministic geometry-only replay. No pixel, elevation or cache inputs."""

from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import json
import math
import subprocess
import sys
from shift import track, combine

HERE = Path(__file__).resolve().parent
PIN = "de4c0654254f7aaa1bbd828ff9665ceb62f0b948"
FILE = "04_月球数据/lalt_orbit/track_windows.csv"
BLOB = "d1ca3de0f2d9cbae5b7909edaf9e9dfdcdfd73ee"
DAYS = ("20080312", "20080629", "20080326")


def coordinates():
    # Immutable public geometry table. Ignore all fields except grouping and lon/lat.
    root = HERE.parents[1]
    key = f"{PIN}:{FILE}"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args]).decode("utf8")

    assert git("rev-parse", "--verify", key).strip() == BLOB
    lines = git("show", key).splitlines()
    assert lines[0].split(",")[:5] == ["date", "row", "utc", "lon_E", "lat_N"]
    points = {day: [] for day in DAYS}
    for line in lines[1:]:
        day, _, _, lon, lat, _ = line.split(",", 5)
        points[day].append((float(lon), float(lat)))
    assert [len(v) for v in points.values()] == [53, 53, 48]
    return points


def distance(p, q):
    lon1, lat1, lon2, lat2 = map(math.radians, (*p, *q))
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 1737.4 * math.asin(math.sqrt(a))


def mm(x):
    return F(round(1000 * x), 1000)


def passage(points, j, thin):
    delta = [distance(p, q) for p, q in zip(points, points[1:])]
    s = [0.0]
    for d in delta:
        assert 0 < d < 5
        s.append(s[-1] + d)
    original = [mm(v - s[-1] / 2) for v in s]
    ids = [i for i in range(len(points)) if not thin or i + 1 not in {8, 21, 34, 47}]
    edges = []
    hits = []
    for i, k in zip(ids, ids[1:]):
        reason = "missing" if k != i + 1 else "distance" if delta[i] > 2.3 else "kept"
        hits.append(reason)
        edges.append(reason == "kept")
    # Preserve every original coordinate and the original centre in both variants.
    x = [original[i] for i in ids]
    y = [0] * len(x)
    a = [mm(0.45 + 0.025 * float(t) + 0.22 * math.sin(0.4 * float(t) + j)) for t in x]
    b = [mm(-0.65 - 0.012 * float(t) + 0.37 * math.cos(0.25 * float(t) - j)) for t in x]
    info = dict(
        day=DAYS[j],
        original=len(points),
        points=len(ids),
        edges=sum(edges),
        skipped=hits.count("missing"),
        long=hits.count("distance"),
        original_long=sum(d > 2.3 for d in delta),
        length_km=mm(s[-1]),
        min_step_km=mm(min(delta)),
        max_step_km=mm(max(delta)),
    )
    assert sum(edges) + info["skipped"] + info["long"] == len(ids) - 1
    return (a, b, y, x), edges, info


def measure(study, tracks):
    def report(radius):
        z = study.bounds(radius)
        assert z.lower <= z.nominal <= z.upper
        for witness, goal in [(z.argmin, z.lower), (z.argmax, z.upper)]:
            assert (
                sum(t.score(*p) for t, p in zip(tracks, witness, strict=True)) / len(tracks)
                == goal
            )
            if radius is not None:
                assert all(
                    abs(p.c) <= t.C * radius and abs(p.s) <= t.S * radius
                    for t, p in zip(tracks, witness)
                )
        return dict(low=z.lower, high=z.upper, where_low=z.argmin, where_high=z.argmax)

    r = study.critical()
    nominal = study.bounds(0).nominal
    key = "low" if nominal > 0 else "high"
    sign = 1 if nominal > 0 else -1
    out = dict(
        nominal=nominal, box=report(1), free=report(None), tie=r.tie, reverse_inf=r.reverse
    )
    if r.tie is not None:
        u = report(r.tie)
        assert u[key] == 0
        out["tie_at"] = u["where_" + key]
        if r.tie:
            assert sign * report(r.tie * F(999, 1000))[key] > 0
    if r.reverse is not None:
        assert r.tie is not None and r.reverse >= r.tie
        assert report(r.reverse)[key] == 0
        after = report(r.reverse + F(1, 1000000))
        assert sign * after[key] < 0
        out["reverse_probe"] = dict(
            extra=F(1, 1000000), score=after[key], at=after["where_" + key]
        )
    elif nominal:
        assert sign * out["free"][key] >= 0
    fits = [p.separate_fit(1) for p in tracks]
    out["separate_box"] = sum(v.difference for v in fits) / len(fits)
    assert out["box"]["low"] <= out["separate_box"] <= out["box"]["high"]
    return out


def run():
    raw = coordinates()
    result = dict(pin=PIN, file=FILE, blob=BLOB)
    for name, thin in (("full", False), ("missing", True)):
        row = [passage(raw[day], j, thin) for j, day in enumerate(DAYS)]
        result[name] = {"geometry": [info for _, _, info in row]}
        for mode in ("point", "edge"):
            for label, c, s in (("both", 1, F(1, 50)), ("shift", 1, 0), ("drift", 0, F(1, 50))):
                group = [
                    track(*args, C=c, S=s, edges=flags if mode == "edge" else None)
                    for args, flags, _ in row
                ]
                single = [measure(t, [t]) for t in group]
                joint = measure(combine(group), group)
                result[name][mode + "_" + label] = dict(passes=single, mean=joint)
                if mode == "edge" and label == "drift":
                    assert result[name]["edge_both"] == result[name]["edge_drift"]
                print(
                    name,
                    mode,
                    label,
                    *(
                        round(float(v), 7) if v is not None else "-"
                        for v in (
                            joint["nominal"],
                            joint["box"]["low"],
                            joint["box"]["high"],
                            joint["tie"],
                            joint["reverse_inf"],
                            joint["free"]["low"],
                            joint["free"]["high"],
                            joint["separate_box"],
                        )
                    ),
                )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    start = perf_counter()
    data = run()
    path = HERE / "geometry.json"
    text = json.dumps(data, default=str, indent=2, ensure_ascii=False) + "\n"
    if sys.argv[1:] == ["--save"]:
        path.write_text(text, encoding="utf8", newline="\n")
    else:
        assert sys.argv[1:] == [] and text == path.read_text(encoding="utf8")
    print("elapsed seconds", round(perf_counter() - start, 3))
