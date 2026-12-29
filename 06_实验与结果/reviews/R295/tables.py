"""R295. Read published aggregate tables only. No imagery, inference, training or rescoring."""
import csv
import json
from math import hypot, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEWS = HERE.parent
RECORDS = REVIEWS.parent / "records"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def select(data, **keys):
    found = [row for row in data if all(row[k] == v for k, v in keys.items())]
    require(len(found) == 1, keys)
    return found[0]


def integers(row, *fields):
    return tuple(int(row[k]) for k in fields)


def three_views():
    # Within-study contrasts only. Neither predictors nor tables are exchanged.
    out = {}
    studies = (
        ("R273", "scores.csv", ("none", "gauss2", "box2")),
        ("R285", "scores.csv", ("none", "trim", "front", "reverse")),
        ("R286", "fresh_scores.csv", ("none", "box2", "unseen", "panel", "witness", "free")),
    )
    for study, name, methods in studies:
        data = [r for r in rows(REVIEWS / study / name)
                if r["scene"] == "pool" and r.get("stress", "0") == "0"]
        out[study] = {}
        for arm in methods:
            total = select(data, arm=arm, area="all")
            parts = [select(data, arm=arm, area=a) for a in ("one", "both", "neither")]
            for key in ("n", "bad", "fixed", "lost", "fine_n", "fine_bad"):
                require(sum(int(t[key]) for t in parts) == int(total[key]), (study, arm, key))
            for r in parts + [total]:
                seed = select(data, arm="none", area=r["area"])
                require(integers(r, "n", "fine_n") == integers(seed, "n", "fine_n"), arm)
                require(int(r["bad"]) == int(seed["bad"]) - int(r["fixed"]) + int(r["lost"]), arm)
            out[study][arm] = dict(
                bad=int(total["bad"]),
                net=int(total["fixed"]) - int(total["lost"]),
                fine_bad=int(total["fine_bad"]),
                bad_by_visibility=[int(r["bad"]) for r in parts],
            )
    a = out["R286"]
    for base, expected in (("unseen", [114, -11, 3]), ("panel", [-9, 20, -3])):
        delta = [x-y for x, y in zip(a[base]["bad_by_visibility"],
                                    a["witness"]["bad_by_visibility"], strict=True)]
        require(delta == expected and sum(delta) == a[base]["bad"] - a["witness"]["bad"], base)
    audit = select(rows(REVIEWS / "R286/audit.csv"), dataset="fresh", scene="pool")
    near, far, veto, forfeit, protect = integers(
        audit, "seed_too_near", "seed_too_far", "veto", "forfeited", "protected")
    require(near + far == a["none"]["bad"] and
            protect - forfeit == a["free"]["bad"] - a["witness"]["bad"], "direction")
    out["direction"] = dict(too_near=near, too_far=far, veto=veto, avoided=protect, missed=forfeit)
    return out


def transfer():
    # No per-pixel intersections are available here. See BOUNDS.md for the proof
    # that on these rows the W successes with N present equal the intersection.
    data = [r for r in rows(RECORDS / "E058/trials.csv")
            if r["area"] == "lower" and r["pool"] in ("N", "W")]
    results = {}
    for pair in ("A_30", "A_270", "B_30", "B_270"):
        def get(arm, layer):
            return select(data, pool=arm, pair=pair, layer=layer)

        n, w = get("N", "gross"), get("W", "gross")
        same = get("W", "same")
        count, deep, shallow = integers(n, "n", "deep", "shallow")
        require(count == deep + shallow, pair)
        for arm, row in (("N", n), ("W", w)):
            all_pts = get(arm, "all")
            require(integers(row, "raw_gross", "deep", "shallow") ==
                    integers(all_pts, "raw_gross", "deep", "shallow") ==
                    (count, deep, shallow), (pair, arm))
            require(int(row["jump"]) == int(row["near"]) + int(row["far"]) ==
                    int(row["rescued_possible"]) == int(row["M_fixed"]) ==
                    int(all_pts["rescued_possible"]), "every gross jump repairs")
            require(int(row["jump"]) <= int(row["pro_meter"]) <= int(row["has"]), arm)
        require(integers(same, "raw_gross", "deep", "shallow") ==
                integers(get("N", "same"), "raw_gross", "deep", "shallow") and
                int(same["raw_gross"]) == int(same["deep"]) + int(same["shallow"]) ==
                int(n["has"]), "same is on N support")
        # Either every eligible N repairs, or N-near and W-near sets are equal
        # by containment and cardinality. Containment uses d_W >= d_N, not a fit.
        require(int(n["has"]) == int(n["jump"]) or int(n["near"]) == int(w["near"]), pair)
        overlap = int(same["rescued_possible"])
        x, y = int(n["jump"]), int(w["jump"])
        require(0 <= overlap <= min(x, y), "possible overlap")
        relaxed = int(n["pro_meter"]) + int(w["pro_meter"]) - overlap
        # On an old shallow miss an unsuccessful N must still be shallow
        # (jump => repair, nonjump moves < .316 m), so W cannot save it.
        n_ok = int(n["pro_meter"])
        w_only = int(w["has"]) - int(n["has"])
        n_deep = int(same["deep"])
        n_near = int(n["near"])
        require(w_only >= 0 and 0 <= n_near <= n_deep <= int(n["has"]), "signed counts")
        signed = n_ok + w_only + n_deep - n_near
        require(signed <= min(count, relaxed), "signed bound alone suffices")
        require(max(x+y-overlap, n_ok, int(w["pro_meter"])) <= signed, "signed capacity")
        results[pair] = dict(all_count=int(get("N", "all")["n"]), gross=count, deep=deep,
                             shallow=shallow, N=x, W=y, intersection=overlap,
                             union=x+y-overlap, relaxed_upper=min(count, relaxed),
                             N_ok=n_ok, W_only=w_only, N_deep=n_deep, N_near=n_near,
                             signed_upper=signed)
    t = {k: sum(s[k] for s in results.values()) for k in results["A_30"]}
    require((t["all_count"], t["gross"], t["deep"]) == (770002, 33577, 32138), "domain")
    need = (t["gross"] + 9) // 10
    require(t["shallow"] < t["union"] == 3210 and t["relaxed_upper"] == 3332 < need,
            "capacity")
    require(t["signed_upper"] == 3277 and t["W_only"] == 3077, "tighter bound")
    cam = json.loads((RECORDS / "E042/predictions.json").read_text("utf-8-sig"))
    fb = float(cam["K"][0][0]) * float(cam["baseline_m"])
    # Conservative: use 63 px for either endpoint, and the raw depth tolerance in R258/audit.py.
    step = 2 * fb / 63**2 + 2e-7 * fb / 63
    require(2/368 > 2e-7, "near jump reduces depth despite initial rounding")
    require(step < 0.316, "a small displacement cannot span the 2 m interval")
    return dict(pairs=results, total=t, need=need, minimum_near=need-t["shallow"],
                missing_jump=need-t["union"], missing_relaxed=need-t["relaxed_upper"],
                missing_signed=need-t["signed_upper"], small_step_m=round(step, 8))


def geometry():
    g = json.loads((REVIEWS / "R201/directions.json").read_text("utf-8-sig"))
    slopes = {k: [round(z/hypot(x, y), 8) for x, y, z in g[k]] for k in ("views", "solar")}
    require(min(slopes["views"]) > 2.46 and max(slopes["solar"]) < 0.70, "lines of sight")
    # Smooth ridge example: use pi < 22/7. No rendering.
    require(3*(22/7)/40 < 1/4 and 21*(22/7)/80 < 4/3, "slope limits")
    p = 3*pi/40
    slopes["third_lamp_gap"] = round(3*p/(5*sqrt(1+p*p)), 8)
    # On [0,40] the two maps are strictly increasing by the same slope limit.
    def image_coordinate(x, sign):
        return x + sign * 12 * sin(pi * x / 40)**2

    for sign, lo, hi in ((1, 19.8, 20.2), (-1, 32., 36.)):
        require(image_coordinate(lo, sign) < 31.9 and image_coordinate(hi, sign) > 32.1,
                "third view brackets")
    require(p*sin(pi*.2/20) < .0075 and p*sin(pi*4/20) > .117, "slope separation")
    gap = .4 * (1/sqrt(1+.0075**2) - 1/sqrt(1+.117**2))
    require(gap > .0025, "third view separation")
    slopes["third_view_conservative_gap"] = round(gap, 8)
    # Interval order at the right ray, in disparity units.
    require(8 - .1 > 4 + .1 and 8 + .1 < 12 - .1, "first hit ordering")
    return slopes


if __name__ == "__main__":
    report = dict(synthetic=three_views(), T11=transfer(), geometry=geometry())
    print(json.dumps(report, indent=2, allow_nan=False))
