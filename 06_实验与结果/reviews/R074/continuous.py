"""Post-hoc continuous-height exclusion at tied NEW endpoints, without registered templates."""
from pathlib import Path
import sys
import json
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (np, F, HERE, DISK, orient, close, infer, must)
from replay import E, S, records, load, generate
from diamond import SCALE as B, limits


def spans(low, high):
    starts = np.concatenate([np.arange(34-n, dtype=np.int64) for n in (1, 2, 4, 8)])
    lengths = np.concatenate([np.full(34-n, n) for n in (1, 2, 4, 8)])
    def sums(a):
        cum = np.r_[0, a.cumsum(dtype=np.int64)]
        return cum[starts+lengths]-cum[starts]
    return starts, lengths, sums(high), 4096*lengths-sums(low)


def pairs(raw, y):
    low, high = raw
    blocks = [spans(low[j, y], high[j, y]) for j in range(2)]
    tables = []
    for side, src, dest in ((-1, *blocks), (1, *blocks[::-1])):
        x, n, f, g = src
        z, m, a, b = dest
        e = np.minimum(9*f[:, None]+7*b, 9*g[:, None]+7*a)
        i, j = np.nonzero((9*e < 49*4096*n[:, None]) & (e < 7*4096*m))
        if len(i):
            tables.append((side, x[i], n[i], z[j], m[j], e[i, j]))
    return tables


def veto(x, y, height, sign, left, right, table):
    """Use the true d range and offset diamond, in units 1/(512*504) m."""
    for side, start, n, second, m, e in table:
        # Source projection 512*x+side*height with unknown shift 2*mu-side*sign*d.
        p = B*(512*x+side*height)
        q = B*(512*x-side*height)
        l, a = (512*start-256)*B, (512*second-256)*B
        r, b = l+512*B*n, a+512*B*m
        slacks = []
        for top, bottom in ((7, 9), (9, 7)):
            dl = [left, right]
            if left < 0 < right:
                dl.append(0)
            for orient0, gap in ((1, bottom*(q-a)+top*(r-p)), (-1, bottom*(b-q)+top*(p-l))):
                worst = min(orient0*(top+bottom)*side*sign*d
                            -abs(bottom-top)*(32*B-abs(d)) for d in dl)
                slacks.append(56*(gap+worst)-bottom*B*e)
        margin = np.minimum.reduce(slacks)
        j = int(margin.argmax())
        if margin[j] > 0:
            return dict(x=int(x), y=int(y), height=int(height), side=side,
                        src=[int(start[j]), int(n[j])], dst=[int(second[j]), int(m[j])],
                        margin=int(margin[j]), e=int(e[j]))
    return None


def rational_check(raw, sign, dleft, dright, hit):
    """Re-evaluate the reported pair with scalar fractions in metres."""
    side, x, y = hit["side"], hit["x"], hit["y"]
    def block(view, spec):
        i, n = spec
        left = F(i)-F(1, 2)
        t = np.s_[view, y, i:i+n]
        return left, left+n, F(int(raw[1][t].sum()), 4096), n-F(int(raw[0][t].sum()), 4096)
    l, r, light, deficit = block(int(side > 0), hit["src"])
    a, b, white, black = block(int(side < 0), hit["dst"])
    e = min(F(9, 7)*light+black, F(9, 7)*deficit+white)
    must(7*4096*e == hit["e"] and min(F(7, 9)*(r-l), b-a) > e, "overlap allowance")
    must(dleft == dright, "unexpected non-point offset for this public case")
    delta = -sign*F(dleft, 256*B)
    height = F(hit["height"], 256)
    bound = F(1, 16)-abs(delta)/2
    values = []
    for mu in (-bound, bound):
        ps = x+side*height/2+mu+side*delta/2
        pt = x-side*height/2+mu-side*delta/2
        for slope in (F(7, 9), F(9, 7)):
            right = pt+slope*(r-ps)
            left = pt+slope*(l-ps)
            gap = min(right-a-e, b-left-e)
            values.append(gap*(512*B*56*slope.denominator))
    must(min(values) == hit["margin"] > 0, "fractional veto check")


def analyze(pred):
    z, domains, actions, rho, (_, l, h, raw) = pred
    domain = domains[-1]
    caps = limits(domains[2], l, h)
    ratios = domain.ratios(actions[-1])
    result = []
    for i, score in ratios.items():
        if score != rho[-1]:
            continue
        s, k = int(domain.sign[i]), int(domain.k[i])
        a, c = domain.a[i], domain.c[i]
        key = s, k
        if key not in caps or caps[key][2] < int(c[DISK[k]].sum())*B:
            result.append(dict(key=key, reason="diamond"))
            continue
        left, right, _ = caps[key]
        # To tie the certificate all thirteen nodes must reach the branch maximum.
        target = a.copy()
        target[DISK[k]] = c[DISK[k]]
        required = -close(-target[None], np.array([k]), True)[0]
        must(required <= c, "impossible top of S")
        lo, hi = orient(np.array([s]), l, h)
        p = int((required-hi[0]).max())
        left = max(left, 8*B*p//(7 if p >= 0 else 9))
        must(left <= right, "forced offsets")
        tables = {}
        report = dict(key=key, reason="unresolved", d=[str(F(left, B)), str(F(right, B))])
        forced = np.flatnonzero((required == c) & (c > 0))
        for j in forced:
            y, x = map(int, divmod(int(j), 33))
            if y not in tables:
                tables[y] = pairs(raw, y)
            bad = veto(x, y, int(z[j]+s*c[j]), s, left, right, tables[y])
            if bad:
                rational_check(raw, s, left, right, bad)
                report.update(reason="contact", **bad)
                break
        result.append(report)
    must(bool(result), "no tied branch")
    return result


def run():
    cases = load(HERE/"diamond.json")["moved"]["not_strict"]
    seed = bytes.fromhex(load(E/"reveal.json")["seed_hex"])
    rows = records(S/"scenes.csv")
    out = {}
    for row in rows:
        if row["case"] in cases:
            w = next(w for w in generate(seed, int(row["group"])) if w["level"] == row["level"])
            pred = infer(w["codes"], w["initial_m"])
            must(pred[3][-1] == F(row["shift"]), "different bound")
            out[row["case"]] = analyze(pred)
    must(set(out) == set(cases), "case inventory")
    remain = [case for case, data in out.items() if any(q["reason"] == "unresolved" for q in data)]
    return dict(unresolved=remain, certificates=out)


if __name__ == "__main__":
    start = perf_counter()
    report = run()
    text = json.dumps(report, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--record"]:
        with (HERE/"continuous.json").open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    must(not sys.argv[1:] or sys.argv[1:] == ["--record"], "unexpected argument")
    must(text == (HERE/"continuous.json").read_text("utf-8"), "changed record")
    print("unresolved", report["unresolved"], "seconds", round(perf_counter()-start, 2))
