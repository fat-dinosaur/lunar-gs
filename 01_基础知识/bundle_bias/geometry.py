"""Restricted geometry: identities, frame/channel membership, counts and weights only."""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
from math import lcm
from pathlib import Path

from channel import Edge


def _fields(file, names, prefix=False):
    """These numeric and identity fields contain no commas or quoted text."""
    with file.open(encoding="utf-8-sig") as stream:
        header = stream.readline().rstrip().split(",")
        index = [header.index(name) for name in names.split()]
        for line in stream:
            split = line.rstrip("\r\n").split(",", max(index)+1 if prefix else -1)
            if file.name == "edges.csv" and split[2] != "same":
                continue
            fields = tuple(split[i] for i in index)
            if any('"' in field for field in fields):
                raise ValueError("unexpected quoted field")
            yield fields


def load(folder):
    folder = Path(folder)
    centers = list(_fields(folder/"centers.csv",
                           "site orbit frames point_count same_multi_frames same_edges same_inv_weight"))
    points = list(_fields(folder/"points.csv", "site key orbit record spot", True))
    pairs = list(_fields(folder/"edges.csv", "site orbit kind key_a key_b delta_record inv_weight weight"))
    if (len(centers), len(points), len(pairs)) != (219, 1266, 696):
        raise ValueError("expected the frozen geometry")
    orbit_sites = Counter(r[1] for r in centers)
    assert len(orbit_sites) == 8 and sorted(orbit_sites.values()) == [23]+[28]*7
    by_key, by_frame = {}, defaultdict(dict)
    sites, frames, site_weights = Counter(), defaultdict(set), {}
    for site, key, orbit, record, spot in points:
        frame, c = (orbit, record), int(spot)
        assert key not in by_key and c not in by_frame[frame] and 1 <= c <= 5
        by_key[key] = site, frame, c
        by_frame[frame][c] = key
        sites[site] += 1
        frames[site].add(frame)
    site_edges = Counter(r[0] for r in pairs)
    for site, orbit, nf, count, multi, ne, inv in centers:
        assert site not in site_weights
        assert int(nf) == len(frames[site]) and sites[site] == int(count) and site_edges[site] == int(ne)
        assert int(multi) == sum(len(by_frame[f]) > 2 for f in frames[site])
        assert int(inv) == 8*orbit_sites[orbit]
        site_weights[site] = Fraction(1, int(inv))
    seen, rows = set(), []
    mass = Counter()
    counts = Counter()
    for site, orbit, kind, x, y, delta, inv, value in pairs:
        s1, f, i = by_key[x]
        s2, f2, j = by_key[y]
        assert kind == "same" and s1 == s2 == site and f == f2 and f[0] == orbit and delta == "0"
        assert x != y and frozenset((x, y)) not in seen
        seen.add(frozenset((x, y)))
        n = len(by_frame[f])
        w = site_weights[site]/len(frames[site])/(n*(n-1)//2)
        assert w == Fraction(1, int(inv)) and abs(w-Fraction(value)) < Fraction(1, 10**16)
        rows.append(Edge(f, x, y, i, j, 0, 0, w))
        counts[tuple(sorted((i, j)))] += 1
        mass[orbit] += w
    assert set(mass.values()) == {Fraction(1, 8)}
    assert Counter(map(len, by_frame.values())) == {2: 570, 3: 42}
    assert counts == {(3, 4): 612, (1, 3): 33, (1, 4): 33, (2, 3): 7,
                      (2, 4): 7, (3, 5): 2, (4, 5): 2}

    def fingerprint(data):
        return hashlib.sha256("".join(",".join(r)+"\n" for r in data).encode("ascii")).hexdigest()

    info = dict(selected_sha256=dict(centers=fingerprint(centers), points=fingerprint(points),
                                    same_pairs=fingerprint(pairs)), sites=len(centers),
                frames=len(by_frame), edges=len(rows), points=len(by_key),
                frame_counts={"two": 570, "three": 42}, orbit_site_counts=sorted(orbit_sites.values()),
                channel_pairs={"-".join(map(str, k)): counts[k] for k in sorted(counts)},
                weight_denominator=lcm(*(e.weight.denominator for e in rows)),
                unique_weights=sorted({str(e.weight) for e in rows}))
    return rows, info
