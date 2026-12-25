"""R018. Read only two pinned geometry blobs. No imagery or observed heights."""
import argparse
import csv
import io
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import atan2, comb, cos, degrees, fsum, hypot, isfinite, radians, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "2a6b8a70897eb0a936d862468db4f8da07d730d0"
BLOBS = {"points.csv": "681399370fe614f68e8846bb4754f36363ebacbb",
         "edges.csv": "000e504b939cf8d57c9eba1f2f5401dd0690112c"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def geometry_rows(filename):
    """Read by immutable Git object ID, even if the worktree has different files."""
    blob = BLOBS[filename]
    data = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=HERE)
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


@dataclass(frozen=True)
class Point:
    site: str
    orbit: int
    record: int
    spot: int
    east: float
    north: float

    @property
    def key(self):
        return f"{self.orbit}/{self.record}/{self.spot}"

    @property
    def frame(self):
        return self.orbit, self.record


@dataclass(frozen=True)
class Edge:
    a: Point
    b: Point
    box: int
    inv: int

    @property
    def kind(self):
        return "same" if self.a.frame == self.b.frame else "cross"

    @property
    def pair(self):
        return self.a.spot, self.b.spot

    @property
    def vector(self):
        return self.b.east-self.a.east, self.b.north-self.a.north

    @property
    def weight(self):
        return Fraction(1, self.inv)


def group(items, key):
    groups = defaultdict(list)
    for x in items:
        groups[key(x)].append(x)
    return groups


def verify_weights(edges):
    """Recompute the planned hierarchy including distinct non-empty direction bins."""
    orbits = group(edges, lambda e: e.a.orbit)
    require(len(orbits) == 8 and len({e.kind for e in edges}) == 1, "wrong series")
    for track in orbits.values():
        sites = group(track, lambda e: e.a.site)
        for window in sites.values():
            frames = group(window, lambda e: (e.a.record, e.b.record))
            for family in frames.values():
                bins = group(family, lambda e: e.box)
                for cell in bins.values():
                    inv = 8*len(sites)*len(frames)*len(bins)*len(cell)
                    require(all(e.inv == inv for e in cell), "incorrect edge weight")
    require(sum(e.weight for e in edges) == 1, "unnormalized weights")


def load_geometry():
    points, positions = {}, {}
    for r in geometry_rows("points.csv"):
        p = Point(r["site"], int(r["orbit"]), int(r["record"]), int(r["spot"]),
                  float(r["east_m"]), float(r["north_m"]))
        require(p.key == r["key"] and p.key not in points and 1 <= p.spot <= 5, "bad key")
        points[p.key] = p
        positions[p.key] = float(r["lon_e_deg"]), float(r["lat_n_deg"])
    result = {"same": [], "cross": []}
    found = set()
    for r in geometry_rows("edges.csv"):
        e = Edge(points[r["key_a"]], points[r["key_b"]], int(r["bin15"]), int(r["inv_weight"]))
        a, b = e.a, e.b
        require(a.site == b.site == r["site"] and a.orbit == b.orbit == int(r["orbit"])
                and (a.record, a.spot) < (b.record, b.spot) and e.kind == r["kind"], "edge order")
        require((a, b) not in found, "duplicate edge")
        found.add((a, b))
        dx, dy = e.vector
        require(abs(hypot(dx, dy)-float(r["distance_m"])) < 3.e-6, "length mismatch")
        # A site chart's north need not be the edge-local north. Preserve
        # the published bin and cross-check using a midpoint tangent plane.
        x1, y1 = positions[a.key]
        x2, y2 = positions[b.key]
        az = degrees(atan2((x2-x1)*cos(radians((y1+y2)/2)), y2-y1)) % 180
        require(int(az//15) == int(float(r["az_mod180_deg"])//15) == e.box, "bin mismatch")
        result[e.kind].append(e)
    expected = {(a, b) for site in group(points.values(), lambda p: p.site).values()
                for a, b in combinations(sorted(site, key=lambda p: (p.record, p.spot)), 2)
                if 20 <= hypot(b.east-a.east, b.north-a.north) <= 100}
    require(expected == found, "incomplete edge set")
    for edges in result.values():
        verify_weights(edges)
    return result


def incidence_rank(pairs):
    """Dimension of differences via a spanning forest. Isolated vertices add zero."""
    adj = defaultdict(set)
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    unseen = set(adj)
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            for v in adj[stack.pop()]:
                if v in unseen:
                    unseen.remove(v)
                    stack.append(v)
    return len(adj)-components


def exact_rank(rows):
    pivots = {}
    for row in rows:
        v = list(map(Fraction, row))
        for j in range(len(v)):
            if v[j] == 0:
                continue
            if j not in pivots:
                pivots[j] = [x/v[j] for x in v]
                break
            v = [x-v[j]*p for x, p in zip(v, pivots[j], strict=True)]
    return len(pivots)


def channel_row(e):
    return tuple(int(s == e.b.spot)-int(s == e.a.spot) for s in range(1, 6))


def channel_after_frames(edges):
    """Eliminate arbitrary frame constants exactly on the contracted frame multigraph."""
    adj = defaultdict(list)
    for e in edges:
        a, b, d = e.a.frame, e.b.frame, channel_row(e)
        adj[a].append((b, d))
        adj[b].append((a, tuple(-x for x in d)))
    potential = {}
    for f in adj:
        if f in potential:
            continue
        potential[f] = (0,)*5
        stack = [f]
        while stack:
            u = stack.pop()
            for v, d in adj[u]:
                if v not in potential:
                    potential[v] = tuple(x+y for x, y in zip(potential[u], d, strict=True))
                    stack.append(v)
    return exact_rank([x+potential[e.a.frame][i]-potential[e.b.frame][i]
                       for i, x in enumerate(channel_row(e))] for e in edges)


def dot(x, y):
    return fsum(a*b for a, b in zip(x, y, strict=True))


def residualize(columns, controls):
    """Weighted columns arrive pre-scaled by sqrt(weight). Reorthogonalize twice."""
    basis = []

    def residual(v):
        v = list(v)
        for _ in range(2):
            for q in basis:
                scale = dot(q, v)
                v = [x-scale*y for x, y in zip(v, q, strict=True)]
        return v

    for col in controls:
        v = residual(col)
        length = sqrt(dot(v, v))
        if length > 1.e-11:
            basis.append([x/length for x in v])
    return [residual(col) for col in columns], len(basis)


def distinguishability(edges, frame_rank, extra_rank):
    """Fraction of the RMS directional signal left after frame and fixed-channel terms."""
    residual_rows = []
    rf = 0
    for site in group(edges, lambda e: e.a.site).values():
        records = sorted({p.record for e in site for p in (e.a, e.b)})
        controls = [[sqrt(e.weight)*(int(e.b.record == r)-int(e.a.record == r))
                     for e in site] for r in records]
        rows = [[sqrt(e.weight)*x for x in (*channel_row(e), *e.vector)] for e in site]
        rem, rank = residualize(zip(*rows), controls)
        residual_rows.extend(zip(*rem))
        rf += rank
    cols = list(zip(*residual_rows))
    rem, rc = residualize(cols[5:], cols[:5])
    require((rf, rc) == (frame_rank, extra_rank), "numeric and exact ranks disagree")
    return [sqrt(dot(v, v)/fsum(float(e.weight)*e.vector[j]**2 for e in edges))
            for j, v in enumerate(rem)]


def max_cut(edges):
    """Maximum normalized weight separating two channel groups. Equal labels never cut."""
    weights = defaultdict(Fraction)
    for e in edges:
        weights[e.pair] += e.weight
    total = sum(weights.values())
    return max(sum((w for (a, b), w in weights.items() if mask[a-1] != mask[b-1]), Fraction())
               for mask in product((0, 1), repeat=5))/total


def degrees_of(edges):
    return Counter(p.key for e in edges for p in (e.a, e.b))


def footprint(edges):
    weights = defaultdict(Fraction)
    total = sum(e.weight for e in edges)
    for e in edges:
        for p in (e.a, e.b):
            weights[p.key] += e.weight/total
    return weights


def graph_rows(series):
    orbits = sorted({e.a.orbit for e in series["same"]})
    for orbit in ["all", *orbits]:
        selected = {k: [e for e in v if orbit == "all" or e.a.orbit == orbit]
                    for k, v in series.items()}
        ranks = {k: incidence_rank((e.a.key, e.b.key) for e in v) for k, v in selected.items()}
        both = selected["same"]+selected["cross"]
        joint = incidence_rank((e.a.key, e.b.key) for e in both)
        ds, dc = map(degrees_of, (selected["same"], selected["cross"]))
        shared = sum(ds[p]*dc[p] for p in ds)
        for kind, edges in selected.items():
            degree = degrees_of(edges)
            rf = incidence_rank((e.a.frame, e.b.frame) for e in edges)
            rc = incidence_rank(e.pair for e in edges)
            extra = channel_after_frames(edges)
            east, north = distinguishability(edges, rf, extra)
            mass = footprint(edges)
            top = min(mass, key=lambda key: (-mass[key], key))
            yield dict(orbit=orbit, kind=kind, sites=len({e.a.site for e in edges}),
                       frames=len({p.frame for e in edges for p in (e.a, e.b)}),
                       points=len(degree), edges=len(edges), components=len(degree)-ranks[kind],
                       rank=ranks[kind], cycles=len(edges)-ranks[kind], max_degree=max(degree.values()),
                       touching_pairs=sum(comb(n, 2) for n in degree.values()),
                       shared_points=len(ds.keys() & dc.keys()), mixed_touching_pairs=shared,
                       union_rank=joint, overlap_rank=sum(ranks.values())-joint,
                       added_by_cross=joint-ranks["same"], frame_rank=rf, channel_rank=rc,
                       channel_after_frame_rank=extra, remaining_rank=ranks[kind]-rf-extra,
                       east_rms_left=east, north_rms_left=north,
                       max_channel_cut=float(max_cut(edges)), worst_lost_key=top,
                       max_lost_mass=float(mass[top]))


def channel_rows(series):
    for kind, edges in series.items():
        cells = [("all", pair, cell) for pair, cell in sorted(group(edges, lambda e: e.pair).items())]
        if kind == "same":
            dominant = [e for e in edges if e.pair == (3, 4)]
            cells.extend((o, (3, 4), v) for o, v in sorted(group(dominant, lambda e: e.a.orbit).items()))
        for orbit, pair, cell in cells:
            weight = sum(e.weight for e in cell)
            yield dict(orbit=orbit, kind=kind, spot_a=pair[0], spot_b=pair[1], edges=len(cell),
                       orbits=len({e.a.orbit for e in cell}),
                       weight_fraction=str(weight), mass=float(weight),
                       east_mean_m=fsum(float(e.weight)*e.vector[0] for e in cell)/float(weight),
                       north_mean_m=fsum(float(e.weight)*e.vector[1] for e in cell)/float(weight),
                       north_min_m=min(e.vector[1] for e in cell), north_max_m=max(e.vector[1] for e in cell))


def csv_table(rows):
    stream = io.StringIO()
    rows = list(rows)
    out = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue()


def gain(base, candidate, reference):
    """Three edge differences, each oriented B minus A, in metres."""
    return abs(base-reference)-abs(candidate-reference)


def gain_interval(base, candidate, reference, radius_m=0., missing_gain_bound_m=None):
    """Shared-reference outer bounds. None means unavailable, not a numeric zero.

    Optional bound is an assumption on absolute gain where a prediction is missing.
    With both predictions but no reference, allow any common reference difference.
    """
    for value in (base, candidate, reference, radius_m, missing_gain_bound_m):
        require(value is None or (not isinstance(value, bool) and isfinite(value)), "invalid value")
    require(radius_m is not None and radius_m >= 0, "invalid radius")
    require(missing_gain_bound_m is None or missing_gain_bound_m > 0, "invalid missing bound")
    if base is None or candidate is None:
        width = float("inf") if missing_gain_bound_m is None else missing_gain_bound_m
        return -width, width
    if reference is None:
        width = abs(base-candidate)
        return -width, width
    # Difference of two absolute errors is monotone between the two predictions
    # and constant on the exterior rays. Extremes over an interval are at its ends.
    a, b = base-reference, candidate-reference
    return tuple(sorted((gain(a, b, -radius_m), gain(a, b, radius_m))))


def review(edges, baseline, candidate, reference, *, radius=lambda e: 0.,
           missing_gain_bound_m=None):
    """Review one locked edge class from endpoint maps. No survivor reweighting.

    Input heights and radius(edge) in metres. Pass None for absent support.
    Complete gain is withheld if any required endpoint is unavailable.
    """
    verify_weights(edges)
    groups = group(edges, lambda e: e.a.orbit)
    records = []
    for e in edges:
        def difference(mapping):
            a, b = mapping.get(e.a.key), mapping.get(e.b.key)
            for x in (a, b):
                require(x is None or (not isinstance(x, bool) and isfinite(x)), "invalid height")
            return None if a is None or b is None else b-a

        z = tuple(difference(m) for m in (baseline, candidate, reference))
        lo, hi = gain_interval(*z, radius(e), missing_gain_bound_m)
        d = None if None in z else gain(*z)
        records.append((e, d, lo, hi, z))

    def report(rows):
        total = sum(e.weight for e, *_ in rows)
        ok = [(e, d) for e, d, *_ in rows if d is not None]
        mass = sum(e.weight for e, _ in ok)/total
        lost = {e.a.site for e, d, *_ in rows if d is None}
        vertices = {p.key for e, *_ in rows for p in (e.a, e.b)}
        n_missing = sum(any(m.get(k) is None for m in (baseline, candidate, reference))
                        for k in vertices)
        def available(j):
            return float(sum(e.weight for e, _, _, _, z in rows if z[j] is not None)/total)

        def absolute_error(j):
            if any(z[j] is None or z[2] is None for *_, z in rows):
                return None
            return fsum(float(e.weight/total)*abs(z[j]-z[2]) for e, _, _, _, z in rows)

        return dict(complete=mass == 1, edges=len(rows), missing_points=n_missing,
                    missing_edges=len(rows)-len(ok), affected_sites=len(lost),
                    coverage=float(mass), baseline_coverage=available(0),
                    candidate_coverage=available(1), reference_coverage=available(2),
                    baseline_mae_m=absolute_error(0), candidate_mae_m=absolute_error(1),
                    gain_m=fsum(float(e.weight/total)*d for e, d in ok) if mass == 1 else None,
                    lower_m=fsum(float(e.weight/total)*l for e, _, l, _, _ in rows),
                    upper_m=fsum(float(e.weight/total)*u for e, _, _, u, _ in rows))

    tracks = {o: report(rows) for o, rows in group(records, lambda r: r[0].a.orbit).items()}
    overall = report(records)
    if overall["complete"]:
        values = [fsum(row["gain_m"] for k, row in tracks.items() if k != o)/(len(groups)-1)
                  for o in groups]
        overall.update(leave_min_m=min(values), leave_max_m=max(values))
    else:
        overall.update(leave_min_m=None, leave_max_m=None)
    return {"all": overall, "tracks": tracks}


def rectangles(series):
    """Adjacent 3->4 differences available through the two edge families."""
    pairs = {e.a.frame: e for e in series["same"] if e.pair == (3, 4)}
    def matching(spot):
        return {(e.a.frame, e.b.frame) for e in series["cross"] if e.pair == (spot, spot)}
    first = matching(3)
    require(first == matching(4) and all(b[1]-a[1] == 1 for a, b in first), "broken rectangles")
    return [(pairs[a], pairs[b]) for a, b in sorted(first)]


def index(items):
    """Build an endpoint map from key/value pairs before duplicates can be overwritten."""
    result = {}
    for key, value in items:
        require(key not in result, "duplicate endpoint")
        result[key] = value
    return result


def coherent_gain(edges, baseline, candidate, reference, mode, limit, *, per_orbit=False):
    """Exact range for a shared scalar perturbation t*mode(edge), |t| <= limit.

    Complete endpoint maps only. Returns extrema, never a fitted calibration.
    """
    verify_weights(edges)
    require(isfinite(limit) and not isinstance(limit, bool) and limit >= 0, "invalid scalar limit")

    def sweep(subset):
        jumps = defaultdict(list)
        start = []
        for e in subset:
            def delta(mapping):
                a, b = mapping[e.a.key], mapping[e.b.key]
                require(all(v is not None and not isinstance(v, bool) and isfinite(v) for v in (a, b)),
                        "complete support required")
                return b-a

            b, c, y = map(delta, (baseline, candidate, reference))
            u, w = mode(e), float(e.weight)
            require(isfinite(u), "nonfinite perturbation")
            start.append(w*gain(b, c, y-limit*u))
            if u != 0:
                jumps[(b-y)/u].append(2*w*abs(u))
                jumps[(c-y)/u].append(-2*w*abs(u))
        pos = -limit
        low = high = value = fsum(start)
        slope = fsum(fsum(changes) for t, changes in jumps.items() if t <= pos)
        for t in sorted(t for t in jumps if pos < t < limit)+[limit]:
            value += slope*(t-pos)
            low, high = min(value, low), max(value, high)
            slope += fsum(jumps[t])
            pos = t
        return low, high

    blocks = group(edges, lambda e: e.a.orbit).values() if per_orbit else [edges]
    return tuple(map(fsum, zip(*(sweep(block) for block in blocks))))


def spot_mode(e):
    # Height offsets (-t/2, +t/2) on spots (3,4), zero elsewhere.
    return .5*(channel_row(e)[3]-channel_row(e)[2])


def sign_tail(wins, n=8):
    """Only for independent fair signs under a specified null. No data input."""
    require(type(n) is int and type(wins) is int and 0 <= wins <= n, "invalid sign count")
    return Fraction(sum(comb(n, k) for k in range(wins, n+1)), 2**n)


def synthetic(series):
    """Artificial heights on independent local charts, never read from a file."""
    points = {p.key: p for e in series["same"] for p in (e.a, e.b)}
    dominant = group([e for e in series["same"] if e.pair == (3, 4)], lambda e: e.a.orbit)
    sign = {o: 1 if edges[0].vector[1] > 0 else -1 for o, edges in dominant.items()}
    require(all(sign[o]*e.vector[1] > 0 for o, edges in dominant.items() for e in edges),
            "unexpected flip within one orbit")

    def field(f):
        return {k: f(p) for k, p in points.items()}

    def h(p, dy=0.):
        return .001*(p.east**2+(p.north+dy)**2)

    def channel(p):
        return {3: -.15, 4: .15}.get(p.spot, 0.)

    baseline = field(h)
    translated = field(lambda p: h(p, 5.))
    no_error = lambda e: 0.
    cases = [
        ("true_nominal", translated, baseline, no_error),
        ("shift_N5", translated, translated, lambda e: .01*hypot(*e.vector)),
        ("fixed_spot", translated, field(lambda p: h(p)+channel(p)),
         lambda e: .30 if e.a.spot != e.b.spot else 0.),
        ("orbit_spot", translated, field(lambda p: h(p)+sign[p.orbit]*channel(p)),
         lambda e: .30 if e.a.spot != e.b.spot else 0.),
    ]
    jitter = field(lambda p: h(p)+.2*(-1)**p.record)
    cases.append(("frame", jitter, jitter, lambda e: 0. if e.kind == "same" else .4))
    for kind, edges in series.items():
        worst = footprint(edges)
        key = min(worst, key=lambda k: (-worst[k], k))
        for name, cand, ref, budget in cases:
            reports = review(edges, baseline, cand, ref, radius=budget)
            common = separate = (None, None)
            if name in ("fixed_spot", "orbit_spot", "shift_N5"):
                mode, size = ((lambda e: .002*e.vector[1]), 5.) if name == "shift_N5" else (spot_mode, .30)
                common = coherent_gain(edges, baseline, cand, ref, mode, size)
                separate = coherent_gain(edges, baseline, cand, ref, mode, size, per_orbit=True)
            for orbit, row in [("all", reports["all"]), *sorted(reports["tracks"].items())]:
                row = {k: row.get(k) for k in reports["all"]}
                if orbit == "all":
                    row.update(scalar_lo_m=common[0], scalar_hi_m=common[1],
                               orbit_lo_m=separate[0], orbit_hi_m=separate[1])
                yield dict(case=name, kind=kind, orbit=orbit, **row)
        # The assumed 1.5 m bound only applies in these artificial failure examples.
        for name, drop in (("one_key", lambda p: p.key == key),
                           ("spot_3", lambda p: p.spot == 3),
                           ("orbit_8155", lambda p: p.orbit == 8155)):
            incomplete = {k: None if drop(p) else translated[k] for k, p in points.items()}
            report = review(edges, baseline, incomplete, translated, missing_gain_bound_m=1.5)
            yield dict(case=name, kind=kind, orbit="all", **report["all"])


def tables(series):
    return {"graph.csv": csv_table(graph_rows(series)),
            "channels.csv": csv_table(channel_rows(series)),
            "stress.csv": csv_table(synthetic(series))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write only the three local review tables")
    args = parser.parse_args()
    series = load_geometry()
    pairs = rectangles(series)
    print("Adjacent 3/4 rectangles:", len(pairs))
    print("Max absolute change of north separation (m):",
          max(abs(a.vector[1]-b.vector[1]) for a, b in pairs))
    print("Max change of separation vector (m):",
          max(hypot(a.vector[0]-b.vector[0], a.vector[1]-b.vector[1]) for a, b in pairs))
    for filename, text in tables(series).items():
        path = HERE / filename
        if args.write:
            path.write_bytes(text.encode())
        else:
            require(path.read_bytes() == text.encode(), f"table mismatch: {filename}")
        print(filename, len(text.splitlines())-1, "rows", "written" if args.write else "verified")
    print("Hypothetical fair-sign upper tails at 7 and 8 wins:", sign_tail(7), sign_tail(8))
