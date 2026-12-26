"""R085 exploratory stresses: no new data. Quantities in mm, except coverage."""
from pathlib import Path
import sys
from itertools import combinations
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import D, T, FOUR, OTHERS, INPUTS, HALF, EPS, PAD, avg, gains, leave, load, check, encode

TARGET = Path(__file__).with_name("robustness.csv")


def tv(seq, line):
    """Infimum total variation permitting the mean to reach line from above."""
    worst = min(seq)
    gap = avg(seq)-line
    if gap <= 0:
        return D(0)
    if worst > line:
        return None
    moved = D(0)
    for x in sorted(seq, reverse=True):
        spread = x-worst
        if spread == 0:
            break
        mass = min(D(1)/len(seq), gap/spread)
        moved += mass
        gap -= mass*spread
        if gap <= D("1e-30"):
            break
    check(abs(gap) < D("1e-25"), "TV arithmetic")
    return moved


def conditional_delete(v, p, ids):
    """Search only whole-track subsets with at least two remaining tracks."""
    n = len(v)
    answer = {}
    for line in (10, 0):
        answer["lose"+str(line)] = (None, "", None, None)
    if min(v) < 10+PAD:
        for k in range(1, n-1):
            options = []
            for removed in combinations(range(n), k):
                keep = n-k
                cov = (sum(p)-sum(p[i] for i in removed))/keep
                if cov <= HALF+EPS:
                    continue
                score = (sum(v)-sum(v[i] for i in removed))/keep
                options.append((score, removed, cov))
            if not options:
                continue
            score, removed, cov = min(options)
            names = "|".join(str(ids[i]) for i in removed)
            for line in (10, 0):
                key = "lose"+str(line)
                if score < line-PAD and answer[key][0] is None:
                    answer[key] = (k, names, score, cov)
            if answer["lose0"][0] or (answer["lose10"][0] and min(v) > PAD):
                break
    return {key+"_"+name: item for key, val in answer.items()
            for name, item in zip(("n", "removed", "remaining_mm", "coverage"), val)}


def knots(r):
    return [D(0), *(r["observed"+str(c)]*1000 for c in (1, 5, 20))]


def band_bound(a, b, i):
    """Lower envelope of comparator minus traditional from monotone concavity."""
    caps = (0, 1, 5, 20)
    x, y = D(caps[i]), D(caps[i+1])
    inner = {x, y}
    curves = []
    for first, second in zip(a, b):
        comp, ref = knots(first), knots(second)
        m = (ref[i]-ref[i-1])/(x-caps[i-1])
        n = (ref[i+2]-ref[i+1])/(caps[i+2]-y) if i == 1 else D(0)
        check(m+PAD >= n, "nonconcave reference")
        if m != n:
            switch = (ref[i+1]-ref[i]+m*x-n*y)/(m-n)
            if x < switch < y:
                inner.add(switch)
        curves.append((comp, ref, m, n))
    scores = []
    for cap in sorted(inner):
        floor = []
        for comp, ref, m, n in curves:
            low = comp[i]+(comp[i+1]-comp[i])*(cap-x)/(y-x)
            high = min(ref[i]+(cap-x)*m, ref[i+1]-(y-cap)*n)
            floor.append(low-high)
        scores.append((avg(floor), cap, (sum(floor)-max(floor))/(len(floor)-1)))
    floor, location, _ = min(scores)
    return floor, location, min(r[2] for r in scores)


def build():
    out = []
    for site, (region, _, _, ids, _) in INPUTS.items():
        data = load(site)
        r = [data["same", "disc", "common", j] for j in ids]
        b = [x[T] for x in r]
        p = [y["coverage"] for y in b]
        for m in OTHERS:
            a = [x[m] for x in r]
            d = [gains(c, t)[1] for c, t in zip(a, b)]
            rec = dict(study=site, region=region, comparator=m, four=int(m in FOUR),
                       tv_loss10=tv(d, 10), tv_zero=tv(d, 0), tv_half=tv(p, HALF),
                       **conditional_delete(d, p, ids))
            for i, tag in ((1, "cap1_5"), (2, "cap5_20")):
                floor, location, loo = band_bound(a, b, i)
                rec[tag+"_lower_mm"] = floor
                rec[tag+"_at_m"] = location
                rec[tag+"_loo_lower_mm"] = loo
            tail = [(x["observed20"]-q*y["mae_m"])*1000 for x, y, q in zip(a, b, p)]
            rec["cap20_up_lower_mm"] = avg(tail)
            rec["cap20_up_loo_lower_mm"] = min(leave(tail, j) for j in range(len(ids)))
            rec["guarantee_5_up"] = int(min(rec[tag+"_lower_mm"] for tag in ("cap5_20", "cap20_up")) > 10+10*PAD
                                        and min(rec[tag+"_loo_lower_mm"] for tag in ("cap5_20", "cap20_up")) > 10*PAD)
            out.append(rec)
    return out


if __name__ == "__main__":
    check(sys.argv[1:] in ([], ["--record"]), "bad options")
    payload = encode(build())
    if sys.argv[1:]:
        with TARGET.open("xb") as f:
            f.write(payload)
    check(TARGET.read_bytes().replace(b"\r\n", b"\n") == payload, "different sensitivity table")
    print("robustness OK")
