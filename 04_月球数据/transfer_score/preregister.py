"""Decision rule for preregistration. Pure arithmetic on scores, no data loading."""
import math
from statistics import median


def decision(flat, stereo, candidate, down8, up8, permuted):
    """Six row-major sequences of 64 ZNCCs. Only None represents a failure."""
    cols = [list(x) for x in (flat, stereo, candidate, down8, up8, permuted)]
    for col in cols:
        if len(col) != 64 or not all(v is None or (math.isfinite(v) and -1 <= v <= 1) for v in col):
            raise ValueError("require 64 scores or None per sequence")
    f, s, c, minus, plus, wrong = cols

    def common(*columns):
        return [i for i in range(64) if all(col[i] is not None for col in columns)]

    def compare(a, b, ids):
        d = [a[i]-b[i] for i in ids]
        return dict(available=len(ids), failed=64-len(ids), wins=sum(v > 0 for v in d),
                    median=median(d) if d else None)

    perturbed = [compare(f, z, common(f, z)) for z in (minus, plus)]
    negative = compare(f, wrong, common(f, wrong))
    sensitive = (all(t["available"] >= 56 and t["median"] >= .05 and t["wins"] >= 43
                     for t in perturbed) and negative["available"] >= 48 and negative["median"] >= .05)
    ids = common(c, s, f)
    gains = []
    for base in (f, s):
        row = compare(c, base, ids)
        groups = [[] for _ in range(16)]
        for i in ids:
            groups[4*(i//16)+(i%8)//2].append(c[i]-base[i])
        row["positive_blocks"] = sum(len(g) >= 3 and median(g) > 0 for g in groups)
        gains.append(row)
    passes = (sensitive and len(ids) >= 56 and all(r["median"] >= .02 and r["wins"] >= 43
              and r["positive_blocks"] >= 12 for r in gains))
    return dict(sensitivity_pass=sensitive, model_pass=passes, flat_minus_down_up=perturbed,
                wrong_site_control=negative, candidate_minus_flat_stereo=gains)


if __name__ == "__main__":
    # Synthetic scores only. Fail closed even when model gains look excellent.
    f, s, c, bad = [[v]*64 for v in (.4, .45, .5, .2)]
    assert decision(f, s, c, bad, bad, bad)["model_pass"]
    assert not decision(f, s, c, bad, f, bad)["sensitivity_pass"]
    assert not decision(f, s, c, bad, bad, [None]*17+bad[:47])["model_pass"]
    assert not decision(f, s, [None]*9+c[:55], bad, bad, bad)["model_pass"]
    clustered = [(.5 if 4*(i//16)+(i%8)//2 < 11 else .35) for i in range(64)]
    r = decision(f, s, clustered, bad, bad, bad)
    assert r["candidate_minus_flat_stereo"][1]["wins"] == 44 and not r["model_pass"]
    try:
        decision(f[:35], s, c, bad, bad, bad)
    except ValueError:
        print("six synthetic decision checks passed")
    else:
        raise AssertionError("lost denominator")
