"""Post-score diagnostics. Do not modify any thresholds or predictions."""
from confirmation import DESIGN, parameters
from evidence import contains, freeze, line_mask, flag
from freeze_run import load


def inspect():
    seal, records = load()
    misses, legacy = [], []
    for r in records:
        i = r["index"]
        p = parameters(i)
        group = seal["groups"][p["group"]]
        estimate = group["estimates"]["Bjoint"]["solution"]
        t = (p["height"], p["bias"])
        d = r["decision"]
        chosen = d["outputs"]["protected"]
        old = d["outputs"]["legacy"]
        if chosen and p["label"] in ("near", "random") and not contains(d["boxes"], t):
            error = [abs(chosen[j]-t[j]) for j in range(2)]
            misses.append((i, DESIGN[i][-1], error, d["radius"],
                           any(e > b+1.e-9 for e, b in zip(error, d["radius"]))))
        if old and (p["label"] in ("strict", "unrelated")
                    or abs(old[0]-t[0]) > 8 or abs(old[1]-t[1]) > 1.25):
            s = freeze(r)
            mask = line_mask(s, r["nominal"], estimate)
            count = sum(bool(flag(3, j) & mask) for j in range(len(s[3])))
            legacy.append((i, p["label"], count, abs(old[0]-t[0]), abs(old[1]-t[1])))
    return misses, legacy


if __name__ == "__main__":
    outside, false = inspect()
    print("accepted outside conditional set", len(outside),
          "exceeding the reported radius", sum(x[-1] for x in outside))
    for item in outside:
        print(*item)
    print("legacy false outputs")
    for item in false:
        print(*item)
