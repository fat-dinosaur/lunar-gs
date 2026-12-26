"""Independent E021 scoring. All gate decisions use integer sample ticks on the 2^-17 grid."""
from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import expected
from formal_input import (HERE, NAMES, REV, TOTAL, BASES, encode, finish, need, pretty,
                          rows, sha)

T = 1 << 17
ARMS = ("control", "corner", "random")
ARM_IDS = range(3)
GROUPS = range(32)
MAIN = frozenset((b, 8) for b, (level, d, eps) in enumerate(BASES)
                 if level in ("step", "mixed", "segments", "crater") and eps == 2**-10)
GATES = ("h1", "h2", "h3")


def tick(v):
    p, q = v.as_integer_ratio()
    need((T*p) % q == 0 and abs(2*p) <= q, "unrepresentable tick")
    return p*T//q


def center(y, z):
    """Fit centered frame difference from centered gradient with 2^48-scaled integers."""
    u, v = ([int(x*2**48) for x in data] for data in (y, z))
    a = [t-s for t, s in zip(u[2:], u[:-2], strict=True)]
    b = [t-s for t, s in zip(v[1:-1], u[1:-1], strict=True)]
    n = len(a)
    numerator = 2*(n*sum(i*j for i, j in zip(a, b, strict=True))-sum(a)*sum(b))
    denominator = n*sum(i*i for i in a)-sum(a)**2
    need(denominator >= 0 and (denominator or not numerator), "centered variance")
    if not denominator:
        return 0., True
    return float(min(F(1, 2), max(F(-1, 2), F(numerator, denominator)))), False


def window(truth, v):
    g, b, arm, m, level, d, eps, gain, bias, y, z = truth
    h = v["dual"]
    boxes = [v[k] for k in NAMES[:3]]+[h["inflated"], h["interval"], v["joint"]]
    t = tick(d)
    units = [(tick(l), tick(r)) for l, r in boxes]
    need(encode(boxes) == encode([[l/T, r/T] for l, r in units]), "lossless endpoint serialization")
    widths, steps = [], []
    for l, r in units:
        step = l if l > 0 else (r if r < 0 else 0)
        need(l <= t <= r and min(0, t) <= step <= max(0, t), "unsafe step")
        need(level != "flat" or r-l == T, "flat")
        steps.append(step)
        widths.append(r-l)
    for j, k in ((0, 1), (0, 2), (3, 4)):
        need(units[j][0] <= units[k][0] <= units[k][1] <= units[j][1], "nesting")
    need(units[5] == (max(units[2][0], units[4][0]), min(units[2][1], units[4][1])), "joint")
    need(h["mode"] == "affine" and h["status"] in ("bounded", "unknown")
         and h["gain"][0] <= gain/1024 <= h["gain"][1], "gain or status")
    raw, zero = center(y, z)
    stops = [steps[-1]/T, 2*steps[-1]/T]
    one, two = [min(max(s, 0), max(min(s, 0), raw)) for s in stops]
    need(min(0, d) <= one <= max(0, d) and min(0, 2*d) <= two <= max(0, 2*d), "clipped proposal")
    key = (g, b, arm, m)
    return key, (t, widths, steps, (raw, one, two), zero, tuple(h["gain"]), units, gain, bias)


def load_batch(path):
    evidence = (HERE/"formal_evidence.json").read_bytes()
    results = json.loads(evidence)
    details, table, meta = {}, {}, {}
    trace = sha256()
    for ident, truth, wire, _, body in rows(path, details):
        try:
            key, packet = window(truth, body)
        except Exception as exc:
            raise ValueError(("scoring", ident, truth[:7])) from exc
        need(key not in table, "duplicate stratum")
        table[key] = packet
        z = truth[-1]
        meta[key] = (ident, int(min(z) < 0 or max(z) > 1), len(body["dual"]["cuts"]),
                     sha(encode(body["dual"])), json.loads(wire)["input_sha256"])
        trace.update(encode([ident, key, packet]))
    need(set(table) == set(product(GROUPS, range(72), ARM_IDS, (4, 8))) and len(table) == TOTAL,
         "stratum product")
    need(results["revision"] == REV and encode(details) == encode(results["input"]), "wrong proof batch")
    need(len(MAIN) == 24 and sum((b, m) in MAIN for _, b, _, m in table) == 2304, "main population")
    for i, name in enumerate(NAMES):
        need(sum(p[2][i] != 0 for p in table.values()) == results["totals"][name+"_directions"],
             "direction discrepancy")
    return table, trace.hexdigest(), sha(evidence), meta, details["registry"]


def decide(n, zero, counts, widths, errors):
    """Threshold tests before division. Inputs are group-arm sums, all in integer ticks."""
    need(n == 24, "arm denominator")
    limits = dict(h1_sign=counts[5] >= 18, h1_width=8*widths[5] <= n*T,
                  h1_error=2*errors[5] < zero, h2_width=200*(widths[1]-widths[2]) >= n*T,
                  h2_sign=counts[2] >= counts[1], h3_A=1000*(widths[2]-widths[5]) >= n*T,
                  h3_B=1000*(widths[4]-widths[5]) >= n*T)
    votes = {gate: all(ok for k, ok in limits.items() if k.startswith(gate)) for gate in GATES}
    return dict((k, int(v)) for k, v in (limits | votes).items())


def group_arm(g, arm, data):
    count = [sum(p[2][j] != 0 for p in data) for j in range(6)]
    widths = [sum(p[1][j] for p in data) for j in range(6)]
    error = [sum(abs(p[0]-p[2][j]) for p in data) for j in range(6)]
    zero = sum(abs(p[0]) for p in data)
    out = dict(group=g, arm=arm, n=len(data), zero_sum=zero)
    for j, name in enumerate(NAMES):
        out[name+"_sign"] = count[j]
        out[name+"_width_sum"] = widths[j]
        out[name+"_ae_sum"] = error[j]
    out.update(decide(len(data), zero, count, widths, error))
    return out


def ballots(groups):
    result = {}
    for gate in GATES:
        flags = [[r[gate] for r in block] for block in groups]
        passed = [i for i, (_, a, b) in enumerate(flags) if a and b]
        result[gate] = {name: sum(row[j] for row in flags) for j, name in enumerate(ARMS)}
        result[gate].update(both=len(passed), threshold_met=len(passed) >= 24, groups=passed,
                            failed_components={name: {k: sum(not block[j][k] for block in groups)
                                                       for k in groups[0][0] if k.startswith(gate+"_")}
                                               for j, name in enumerate(ARMS)})
    return result


def describe(data):
    n = len(data)
    out = dict(n=n, zero_mae=sum(abs(p[0]) for p in data)/(n*T),
               gain_restricted=sum(p[5] != (.75, 1.25) for p in data),
               mean_gain_width=sum(p[5][1]-p[5][0] for p in data)/n,
               zero_variance=sum(p[4] for p in data))
    for j, name in enumerate(NAMES):
        count = sum(p[2][j] != 0 for p in data)
        out[name] = dict(direction=count, abstain=n-count, full=sum(p[1][j] == T for p in data),
                         mean_width=sum(p[1][j] for p in data)/(n*T),
                         mae=sum(abs(p[0]-p[2][j]) for p in data)/(n*T))
    for j, name in enumerate(("raw", "clip", "double")):
        errors = [abs(F(p[3][j])-F(p[0], T)) for p in data]
        out[name] = dict(mae=float(sum(errors)/n), worst=float(max(errors)),
                         wrong=sum(p[3][j]*p[0] < 0 for p in data),
                         worse=sum(err > F(abs(p[0]), T) for err, p in zip(errors, data, strict=True)),
                         better=sum(err < F(abs(p[0]), T) for err, p in zip(errors, data, strict=True)),
                         stationary=sum(p[3][j] == 0 for p in data),
                         overshoot=sum(abs(p[3][j])*T > abs(p[0]) and p[3][j]*p[0] > 0 for p in data))
        if j:
            need(out[name]["wrong"] == out[name]["worse"] == 0, "unsafe relative step")
    need(not out["clip"]["overshoot"], "crossed truth")
    for j, k, tag in ((1, 2, "pair_to_shared"), (2, 5, "A_to_J"), (4, 5, "B_to_J")):
        out[tag] = dict(narrower=sum(p[1][j] > p[1][k] for p in data),
                        wider=sum(p[1][j] < p[1][k] for p in data),
                        direction_gained=sum(p[2][j] == 0 and p[2][k] != 0 for p in data),
                        direction_lost=sum(p[2][j] != 0 and p[2][k] == 0 for p in data))
    return out


def strata(table):
    blocks = defaultdict(list)
    for (group, b, arm, m), p in table.items():
        level, d, e = BASES[b]
        main = (b, m) in MAIN
        keys = ["all", "m"+str(m)+"_eps"+("10" if e == 2**-10 else "28"), level, "all_"+ARMS[arm]]
        if main:
            keys.extend(("main", "main_"+ARMS[arm], "main_"+level,
                         "main_abs"+str(abs(int(64*d)))))
            if abs(d) == 1/64:
                keys.append("small_"+ARMS[arm])
        if m == 8 and e == 2**-10 and level in ("weak", "flat"):
            keys.append(level+"_long_"+ARMS[arm])
        for name in keys:
            blocks[name].append(p)
    out = {k: describe(v) for k, v in blocks.items()}
    for key, n in {"main": 2304, "all": 13824, "weak": 2304, "flat": 2304,
                   **{"main_"+arm: 768 for arm in ARMS},
                   **{"small_"+arm: 256 for arm in ARMS}}.items():
        need(out[key]["n"] == n, "stratum "+key)
    return out


def pairs(table, arm, only_main):
    both = [(p, table[g, b, arm, m]) for (g, b, a, m), p in table.items()
            if a == 0 and (not only_main or (b, m) in MAIN)]
    n = len(both)
    need(n == (768 if only_main else 4608), "control pairing")
    out = dict(n=n)
    for j, method in enumerate(NAMES):
        widths = [q[1][j]-p[1][j] for p, q in both]
        out[method] = dict(sign_lost=sum(p[2][j] != 0 and q[2][j] == 0 for p, q in both),
                           sign_gained=sum(p[2][j] == 0 and q[2][j] != 0 for p, q in both),
                           wider=sum(w > 0 for w in widths), narrower=sum(w < 0 for w in widths),
                           mean_width_delta=sum(widths)/(n*T),
                           mean_ae_delta=sum(abs(q[0]-q[2][j])-abs(p[0]-p[2][j])
                                             for p, q in both)/(n*T))
    return out


def analyze(path):
    table, trace, proof, meta, pins = load_batch(path)
    groups = [[group_arm(g, arm, [table[g, b, arm, m] for b, m in sorted(MAIN)])
               for arm in ARM_IDS] for g in GROUPS]
    summary = dict(revision=REV, formal_evidence_sha256=proof, row_trace_sha256=trace, ticks=T,
                   group_arms=96, primary_windows=2304, voting_windows=1536, independent_groups=32,
                   gates=ballots(groups), strata=strata(table),
                   control_pairs={("main_" if only else "all_")+ARMS[arm]: pairs(table, arm, only)
                                  for only in (True, False) for arm in (1, 2)})
    summary["expected_publication"] = expected(table, meta, groups, summary, ARMS, MAIN, pins)
    body = StringIO(newline="")
    writer = csv.DictWriter(body, fieldnames=list(groups[0][0]), lineterminator="\n")
    writer.writeheader()
    for block in groups:
        writer.writerows(block)
    return {"formal_groups.csv": body.getvalue().encode("ascii"), "formal_scores.json": pretty(summary)}


if __name__ == "__main__":
    need(len(sys.argv) == 2 or sys.argv[2:] == ["--write"], "ZIP [--write]")
    finish(analyze(sys.argv[1]), len(sys.argv) == 3)
