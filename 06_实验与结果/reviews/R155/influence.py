"""Post-hoc sensitivity using all 160 single deletions, with no new draws or fits."""
import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as rc


def deletion_counts(groups):
    maxima, _, _ = rc.calibrate(groups)
    methods = ("native_score", "cone_score", "profile_abs")

    @cache
    def results(m, threshold):
        n = []
        flat = 0
        for g in rc.EVAL:
            rows = [rc.vote(r, m, threshold) for r in groups[g] if r["primary"] or r["flat"]]
            n.append(sum(x["ok"] for x in rows))
            flat += any(x["flat"] and x["use"] for x in rows)
        return n, flat

    patterns = {}
    for omit in [None, *rc.CAL]:
        q = tuple(sorted(maxima[g][m] for g in rc.CAL if g != omit)[-2] for m in methods)
        if q not in patterns:
            out = [results(m, v) for m, v in zip(methods, q, strict=True)]
            (native, _), (cone, _), (ref, _) = out
            diff = [u-v for u, v in zip(native, cone, strict=True)]
            pairs = rc.paired(diff)
            patterns[q] = dict(removed=[], thresholds=dict(zip(methods, q, strict=True)),
                               hits={m: sum(w) for m, (w, k) in zip(methods, out, strict=True)},
                               K={m: k for m, (w, k) in zip(methods, out, strict=True)},
                               native_vs_cone={x: pairs[x] for x in ("w", "t", "l", "net")},
                               main_lower_tick=rc.lower([u-v for u, v in zip(native, ref, strict=True)]))
        patterns[q]["removed"].append(omit)
    return list(patterns.values())


def extra():
    groups = rc.load()
    _, _, q = rc.calibrate(groups)
    cases = {}
    hit_pairs = Counter()
    for g in rc.EVAL:
        for r in groups[g]:
            if not r["primary"]:
                continue
            native, cone = (rc.vote(r, m, q[m]) for m in ("native_score", "cone_score"))
            hit_pairs[(r["turn"], native["ok"], cone["ok"])] += 1
            if r["turn"] == 0 and r["w"] == "D10":
                if not native["use"] and native["lo"] <= native["raw"] <= native["hi"]:
                    cases.setdefault("best_raw_hit_removed", []).append((native["ae"], native))
                if native["use"] and not native["ok"]:
                    cases.setdefault("lowest_score_false_depth", []).append((native["score"], native))
                if native["z"] < 0:
                    cases.setdefault("wrong_sign", []).append((native["z"], native))
    examples = {}
    for name, rows in cases.items():
        if name == "best_raw_hit_removed":
            rows = [(abs(x["raw"] - x["d"]), x) for _, x in rows]
        x = min(rows, key=lambda z: z[0])[1]
        row = groups[x["g"]][x["s"]]
        examples[name] = dict(native=x, status=row["pred"]["status"],
                              cone=rc.vote(row, "cone_score", q["cone_score"])["z"])
    return dict(deletions=deletion_counts(groups), examples=examples,
                common_hits=[dict(turn=t, native=n, cone=c, count=hit_pairs[t, n, c])
                             for t in (0, 1) for n in (True, False) for c in (True, False)])


if __name__ == "__main__":
    text = json.dumps(extra(), indent=2, sort_keys=True) + "\n"
    dest = rc.HERE / "influence.json"
    if sys.argv[1:] == ["--create"]:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    rc.check(dest.read_text(encoding="utf-8") == text, "influence")
    print(dest.name, rc.digest(text.encode()))
