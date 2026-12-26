"""Verify the embedded keys and exact edge weights against two pinned public Git blobs."""
from collections import Counter, defaultdict
from csv import DictReader
from io import StringIO
from itertools import combinations
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
BASE = "5331ee92182e2a903f2de0834609f405d960112c"
BLOBS = {
    "points": "681399370fe614f68e8846bb4754f36363ebacbb",
    "edges": "000e504b939cf8d57c9eba1f2f5401dd0690112c",
}


def read_public(name, fields):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE)

    path = f"{BASE}:04_月球数据/lunokhod_sites/{name}.csv"
    if git("rev-parse", path).decode("ascii").strip() != BLOBS[name]:
        raise ValueError("unrecognized geometry")
    csv = git("cat-file", "blob", BLOBS[name]).decode("utf-8-sig")
    for row in DictReader(StringIO(csv)):
        if name == "edges" and row["kind"] != "same":
            continue
        yield tuple(row[f] for f in fields.split())


def geometry():
    points = list(read_public("points", "key orbit record spot"))
    pairs = list(read_public("edges", "key_a key_b orbit inv_weight"))
    assert len(points) == 1266 and len(pairs) == 696
    grouped = defaultdict(list)
    for key, orbit, record, spot in points:
        assert key == "/".join((orbit, record, spot)) and spot in "12345" and len(spot) == 1
        grouped[orbit, record].append(spot)
    assert Counter(map(len, grouped.values())) == {2: 570, 3: 42}
    published = {(a, b): int(inv) for a, b, o, inv in pairs}
    assert len(published) == len(pairs)
    groups = defaultdict(list)
    rebuilt = {}
    for (o, r), spots in grouped.items():
        s = "".join(sorted(spots))
        keys = [f"{o}/{r}/{c}" for c in s]
        edges = list(combinations(keys, 2))
        den, = {published[e] for e in edges}
        assert all(a != b for a, b in edges)
        groups[o, den, s].append(r)
        rebuilt.update({e: den for e in edges})
    assert rebuilt == published
    assert all(a.startswith(o+"/") and b.startswith(o+"/") for a, b, o, _ in pairs)
    lines = []
    for (o, den, spots), records in sorted(groups.items()):
        records = sorted(records, key=int)
        for start in range(0, len(records), 10):
            lines.append(" ".join([o, str(den), spots, *records[start:start+10]]))
    return "\n".join(lines), published


def verify(bounds):
    table, pairs = geometry()
    assert table == bounds._TABLE.strip()
    exact = {(a, b): bounds._TOTAL//units
             for o, r, group, units in bounds.FRAMES
             for a, b in combinations(group, 2)}
    assert exact == pairs
    return dict(base=BASE, objects=BLOBS, points=len(bounds.KEYS), frames=len(bounds.FRAMES),
                edges=len(exact), denominator=bounds._TOTAL)


if __name__ == "__main__":
    print(geometry()[0])
