"""DD01 verification on pinned public geometry and invented height columns only."""

import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import hypot
from pathlib import Path
import subprocess
import sys

import double_difference as dd

HERE = Path(__file__).resolve().parent
PIN = "2d815f29a9ce64d17b36de0aaafa5b5541403c75"
BLOBS = {
    "points": "681399370fe614f68e8846bb4754f36363ebacbb",
    "edges": "000e504b939cf8d57c9eba1f2f5401dd0690112c",
}


def public(name):
    spec = f"{PIN}:04_月球数据/lunokhod_sites/{name}.csv"

    def read(*opts):
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), *opts]).decode("utf8")

    if read("rev-parse", "--verify", spec).strip() != BLOBS[name]:
        raise ValueError("unrecognised public geometry")
    return csv.DictReader(read("show", spec).splitlines())


def geometry():
    coords = {}
    frames = defaultdict(set)
    for p in public("points"):
        k = p["key"]
        assert k not in coords and k == "/".join(p[v] for v in ("orbit", "record", "spot"))
        frames[p["site"], int(p["record"])].add(k)
        coords[k] = F(p["east_m"]), F(p["north_m"])
    assert set(coords) == set(dd.keys()) and len(coords) == 1266
    assert Counter(map(len, frames.values())) == {2: 570, 3: 42}
    edges = {(e["kind"], e["key_a"], e["key_b"]) for e in public("edges")}
    assert Counter(e[0] for e in edges) == {"same": 696, "cross": 1883}
    assert {("same", a, b) for f in frames.values() for a, b in combinations(sorted(f), 2)} == {
        e for e in edges if e[0] == "same"
    }
    expected = set()
    for (site, r), f in frames.items():
        if (site, r + 1) in frames:
            expected.add(
                tuple(
                    next(k for k in v if k.endswith("/" + spot))
                    for v in (f, frames[site, r + 1])
                    for spot in ("3", "4")
                )
            )
    actual = set()
    du = []
    tracks = {}
    for orb, (fs, pairs, w) in dd._DESIGNS.items():
        sites = dd._layout(orb)
        for group in sites:
            lo = int(group[0][0].split("/")[1])
            for j, f in enumerate(group):
                assert set(f) == frames[f"{orb}-{lo}-{len(group)}", lo + j]
        assert sum(w.values()) == sum(z for _, z in pairs) == 1
        for corners, _ in pairs:
            a, b, c, d = corners
            assert ("cross", a, c) in edges and ("cross", b, d) in edges
            assert ("same", a, b) in edges and ("same", c, d) in edges
            actual.add(corners)
            du.append(
                [
                    float((coords[d][j] - coords[c][j]) - (coords[b][j] - coords[a][j]))
                    for j in (0, 1)
                ]
            )
        # Independent full-data rank identity in the special 3,4 plus optional spot layout.
        extras = Counter(f[2][-1] for f in fs if len(f) == 3)
        within = len(fs) - len(sites)
        between = len(sites) - 1
        rare = sum(v - 1 for v in extras.values())
        rank, _ = dd._project(fs, w, set(w), [])
        assert rank == within + between + rare
        tracks[orb] = dict(
            sites=len(sites),
            eligible_sites=sum(len(v) > 1 for v in sites),
            frames=len(fs),
            keys=len(w),
            extra_spots=dict(sorted(extras.items())),
            local=within,
            between=between,
            third=rare,
            rank=rank,
        )
    assert actual == expected and len(expected) == 393
    assert sum(v["rank"] for v in tracks.values()) == 633
    assert sum(v["eligible_sites"] for v in tracks.values()) == 215
    peak = max(hypot(x, y) for x, y in du)
    assert abs(peak - 0.044741) < 1e-6
    return coords, dict(
        orbits=tracks,
        max_delta_baseline_m=peak,
        max_abs_north_m=max(abs(y) for _, y in du),
        max_abs_east_m=max(abs(x) for x, _ in du),
    )


def signals(coords):
    # Site origins are local. These are probes of the linear operator, not lunar models.
    modes = {
        name: {}
        for name in (
            "zero",
            "nuisance",
            "alternating",
            "site_step",
            "third",
            "plane_N",
            "quadratic",
            "translated_quadratic",
            "third_constant",
        )
    }
    for oi, orb in enumerate(dd._DESIGNS):
        count = Counter()
        for j, group in enumerate(dd._layout(orb)):
            for f in group:
                for k in f:
                    _, record, spot = map(int, k.split("/"))
                    e, n = coords[k]
                    sign = 1 if spot == 4 else -1 if spot == 3 else 0
                    modes["zero"][k] = 0
                    modes["nuisance"][k] = F(record**2, 23) + F((-1) ** oi * spot**2, 7)
                    modes["alternating"][k] = F(sign * (-1) ** record, 2)
                    modes["site_step"][k] = F(sign * (-1) ** j, 2)
                    modes["third"][k] = 0 if sign else (-1) ** count[spot]
                    modes["third_constant"][k] = int(not sign)
                    modes["plane_N"][k] = n / 10
                    modes["quadratic"][k] = (e * e + n * n) / 1000
                    modes["translated_quadratic"][k] = (e * e + (n + 5) ** 2) / 1000
                    count[spot] += 1
    return modes


def example():
    coords, details = geometry()
    v = signals(coords)
    pred = {
        "gs": v["zero"],
        "inverse": v["alternating"],
        "site": v["site_step"],
        "fixed": v["nuisance"],
        "third": v["third"],
        "plane": v["plane_N"],
    }
    return pred, v["zero"], details, v


def run():
    pred, y, details, v = example()
    report = dd.score(pred, y)

    def stats(data, control):
        return {
            mode: data["comparisons"][control][mode]["equal_orbit"]["full"]
            for mode in ("closure", "projection")
        }

    totals = {name: stats(report, name) for name in report["comparisons"]}
    assert totals["inverse"]["closure"]["gap"] == 2
    assert totals["inverse"]["closure"]["tie_m_per_record"] == 0.5
    assert totals["inverse"]["projection"]["gap"] > 0
    for name in ("fixed", "site", "third"):
        assert totals[name]["closure"]["gap"] == 0
    assert totals["fixed"]["projection"]["gap"] == 0
    assert all(totals[name]["projection"]["gap"] > 0 for name in ("site", "third"))
    alt = dd.score(pred, v["alternating"])
    flips = stats(alt, "inverse")
    for mode in flips:
        assert flips[mode]["gap"] == -totals["inverse"][mode]["gap"]
    other = dict(
        pred, inverse=v["translated_quadratic"], gs=v["quadratic"], third=v["third_constant"]
    )
    plane = stats(dd.score(other, v["quadratic"]), "inverse")
    assert plane["closure"]["gap"] < 0.000213
    # An extra spot with only one occurrence in an orbit contributes no new contrast.
    for orb, item in details["orbits"].items():
        item["third_probe_m2"] = report["comparisons"]["third"]["projection"]["by_orbit"][orb][
            "full"
        ]["gap"]
    censor = {}
    for case in ("no_spot3", "no_middle", "no_8155", "thirds_missing"):
        missing = set()
        for orb in dd._DESIGNS:
            for site in dd._layout(orb):
                for j, f in enumerate(site):
                    for k in f:
                        if (
                            (case == "no_spot3" and k.endswith("/3"))
                            or (case == "no_middle" and len(site) == 3 and j == 1)
                            or (case == "no_8155" and orb == "8155")
                            or (case == "thirds_missing" and k[-1] not in "34")
                        ):
                            missing.add(k)
        comp = dd.score(
            dict(
                pred, inverse={k: None if k in missing else z for k, z in pred["inverse"].items()}
            ),
            y,
        )["comparisons"]["inverse"]
        censor[case] = dict(
            missing=len(missing), **{m: comp[m]["equal_orbit"] for m in ("closure", "projection")}
        )
    assert censor["no_spot3"]["closure"]["n"] == 0
    assert censor["thirds_missing"]["closure"]["status"] == "complete"
    assert censor["thirds_missing"]["projection"]["rank"] == 604
    assert censor["no_middle"]["closure"]["n"] == 37
    assert censor["no_8155"]["projection"]["status"] == "missing"
    return dict(
        source=PIN,
        objects=BLOBS,
        geometry=details,
        synthetic=totals,
        reference_channel_change=flips,
        common_north_shift_5m=plane,
        missing=censor,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    result = run()
    src = json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
    target = HERE / "checks.json"
    if sys.argv[1:] == ["--save"]:
        target.write_text(src, encoding="utf8", newline="\n")
    else:
        assert not sys.argv[1:] and target.read_text(encoding="utf8") == src
    print("DD01 public geometry and synthetic cases verified")
