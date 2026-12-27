"""Read only the two published R159 summaries. No image, package or camera access."""
import hashlib
import json
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(name, digest):
    data = Path(__file__).with_name(name).read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, name)
    return json.loads(data)


def main():
    record = read("replay.json", "b1ae977789a72e4cb575e5d1f742fc1967b23239cf20525ac10c67706bca6b3f")
    points = read("roots.json", "d0e37add591d399f9f775c441fcb47f05507beadaba2d1baa2360105fc974caf")["points"]
    curves = record["curves"]
    scenarios = ("base", "east", "west", "north", "south")
    panels = {(k, s) for k in range(-7, 8) for s in scenarios}
    check(len(curves) == 75 and {(r["k"], r["scenario"]) for r in curves} == panels, "curve set")
    qa = record["quality"]
    check(len(qa) == 30 and {(q["k"], q["pid"]) for q in qa} ==
          {(k, pid) for k in range(-7, 8) for pid in record["identity"]}, "rectangle set")
    check(all(q["size"] == q["valid"] and not (q["unknown_reserved"] or q["nonpositive"]) for q in qa),
          "rectangle masks")
    print("rectangle positions", sum(q["size"] for q in qa))
    print("scenario  n valid maxima midpoints valid_mid | grid k m score | mid k m score | table expanded legacy")
    for s in scenarios:
        group = [r for r in curves if r["scenario"] == s]
        print(s, *(sum(r[key] for r in group) for key in ("n", "valid", "maxima", "midpoints", "valid_mid")),
              end=" ")
        for role in ("best", "mid_best"):
            r = max(group, key=lambda t: t[role]["score"])
            print("|", r["k"], r[role]["m"], round(r[role]["score"], 9), end=" ")
        print("|", *(round(max(r[key+"_bound"] for r in group), 9) for key in ("table", "expanded", "legacy")))
    print("totals", {key:sum(r[key] for r in curves) for key in
                     ("n", "valid", "maxima", "midpoints", "valid_mid", "mid_above_both", "mid_comparable")})
    print("improved curves", sum(r["mid_best"]["score"] > r["best"]["score"] for r in curves),
          "largest local gain", max(r["mid_gain"] for r in curves))
    print("screen deltas", {key:max(r["max_abs"][key] for r in curves) for key in curves[0]["max_abs"]})
    print("exchange grid / mid / roots", max(r["max_exchange"] for r in curves),
          max(r["mid_exchange"] for r in curves), max(p["max_exchange"] for p in points))
    want = {}
    for r in curves:
        check(r["mid_hits"] == r["potential"] == 0 and
              r["adaptive"] == dict(used=0, remaining=0, best=None, hits=0), "unresolved")
        check(max(r[key+"_bound"] for key in ("table", "expanded", "legacy")) < .96, "cell")
        for role in ("best", "risk", "mid_best"):
            t = r[role]
            val = min(t["corr"]) if min(t["rms_min"]) >= .003 else None
            check(val == t["score"] and (val is None or val < .96), "sample")
            want[r["k"], r["scenario"], role] = (t["m"], val is not None)
    seen = {}
    for p in points:
        for role in p["roles"]:
            key = (p["k"], p["scenario"], role)
            check(key not in seen, "duplicate role")
            seen[key] = (p["m"], p["fast_ok"])
        ok = min(p["raw_min_rms"]) >= .003
        check(ok == p["raw_ok"] == p["fast_ok"] and not p["meets"] and
              (not ok or min(p["raw_corr"]) < .96), "original ray")
    check(seen == want and len(points) == len({(p["k"],p["scenario"],p["m"]) for p in points}), "roles")
    print("roles / points / RMS-eligible / projections", len(seen), len(points),
          sum(p["raw_ok"] for p in points), len(points)*170)
    for key in ("a", "b"):
        print(key, [(min if j == 3 else max)(p[key][j] for p in points) for j in range(4)])
    print("max raw delta", *(max(p[key] for p in points) for key in ("max_corr_delta", "max_rms_delta")))
    top = max((p for p in points if p["raw_ok"]), key=lambda p: min(p["raw_corr"]))
    print("best checked raw", top["k"], top["scenario"], top["m"], top["raw_corr"], top["raw_min_rms"])
    print("PASS (published summaries only)")


if __name__ == "__main__":
    main()
