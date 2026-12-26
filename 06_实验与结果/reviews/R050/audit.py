"""R050 numerical and adversarial cross-checks. Run on the pinned public code only."""
from blocker import HERE, np, ps, proof as pr
from independent import (Reference, Q, D, H, G, S, CAP, L, at_tick, spatial,
                         rhs, hull, B, TAIL)
from copy import deepcopy
from itertools import combinations, product
from math import inf, nextafter
import sys
import json
import platform
import warnings

import psutil
import scipy

FULL = [-.5, .5]


def cert(parts):
    status, limits = hull([(ticks[0], ticks[-1]) for _, ticks in parts])
    return dict(version="E018.displacement.1", status=status, interval=limits,
                cuts=[dict(column=c, ticks=ticks) for c, ticks in parts])


def rejects(args, c):
    try:
        ps.verify(*args, c)
    except ValueError as e:
        return str(e)
    raise AssertionError(("unexpected acceptance", c))


def compare_columns(table):
    out = []
    ticks = [-L, 1-L, -513, -1, 0, 1, 501, L-1, L]
    # scalar integer references at both edges, interior, all phases tested separately
    for m in [0, 1, 8]:
        n = 2*m+1
        for mode in ["left", "right", "right_negative", "unbalanced", "cancellation", "dense"]:
            c = [0]*(2*n)
            if mode == "left":
                c[0] = CAP
            elif mode == "right":
                c[-1] = CAP
            elif mode == "right_negative":
                c[n] = -CAP
            elif mode == "unbalanced":
                c[n-1], c[-1] = CAP-1, -1
            elif mode == "cancellation":
                c[0], c[n] = -CAP//2, CAP//2
            else:
                c = [(-1)**(i+i//n)*(CAP//(2*n)) for i in range(2*n)]
                c[0] += CAP-sum(map(abs, c))
            assert sum(map(abs, c)) == CAP
            raw = [at_tick(table, c, x) for x in ticks]
            col = pr.Column((Q(0),)*(2*n), Q(0), c)
            assert raw == [col.support(x) for x in ticks]
            assert max(raw) <= CAP*(S*H+8705) < 2**63
            out.append(dict(m=m, mode=mode, column=c, raw=raw))
    sums = [sum(map(int, table[i::D//H])) for i in range(D//H)]
    assert max(sums) <= S*H+8705 and CAP*S < 2**63
    return dict(ticks=ticks, tests=out, tiling_excess=[s-S*H for s in sums],
                max_int64_sum_bound=CAP*(S*H+8705), max_observed=max(max(o["raw"]) for o in out))


def near_threshold(table):
    trials = []
    for c, a, b in [([-1, 0], -L, 1), ([1, 0], -L, L), ([0, -1], -1, 0),
                    ([-1, 1], -L, -1), ([1-CAP, 1], -L, 0), ([3, -5], -1, 1)]:
        u, v = (at_tick(table, c, t) for t in (a, b))
        _, threshold = rhs(c, u, v, b-a)
        e = Q(1, 4096)
        k = 0 if c[0] else 1
        x = (threshold + sum(map(abs, c))*e)/c[k]
        evidence = cert([(c, [a,b])])
        decisions = {}
        for sign in [-1, 0, 1]:
            yy = [[0], [0]]
            yy[k][0] = x + Q(sign, 2**200*c[k])
            args = (*yy, e)
            if sign == 1:
                decisions[str(sign)] = list(ps.verify(*args, evidence))
            else:
                decisions[str(sign)] = rejects(args, evidence)
                assert decisions[str(sign)] == "unproved cut"
        trials.append(dict(c=c, ticks=[a,b], equality_x=str(x), field=k, decisions=decisions))
    t = -spatial(0)
    assert Q(float(t)) == t
    cut = cert([([-1, 0], [-L, 0])])
    around = []
    for f in [nextafter(float(t), -inf), float(t), nextafter(float(t), inf)]:
        args = ([f], [0], 0)
        got = list(ps.verify(*args, cut)) if f < t else rejects(args, cut)
        around.append([f.hex(), got])
    return dict(eps=str(Q(1, 4096)), residual_offset="sign * 2^-200", trials=trials, ulps=around)


def partitions():
    cuts = list(combinations([-L, -1, 0, 1, L], 2))
    counts = dict(conflict=0, bounded=0, unknown=0)
    for flags in product([0, 1], repeat=len(cuts)):
        chosen = [s for s, use in zip(cuts, flags) if use]
        ref = hull(chosen)
        assert ref == pr.result(chosen[::-1])
        counts[ref[0]] += 1
    assert hull([(-L, 0), (1, L)]) == ("bounded", [0., 1/D])
    # The following radiometry is deliberately inconsistent; isolates proof syntax and budget.
    args = ([-1], [0], 0)
    c = [-CAP, 0]
    tests = {}
    for name, rows in dict(single=[list(range(-L, -L+512))],
                           full=[[-L, 0], [0, L]], gap=[[-L, 0], [1, L]],
                           repeated=[[1,L]]*24, one_interior=[[-1,1]]).items():
        obj = cert([(c, r) for r in rows])
        tests[name] = [obj["status"], list(ps.verify(*args, obj))]
    parts = []
    start = -L
    for count in [21]*23+[29]:
        parts.append((c, list(range(start, start+count))))
        start += count-1
    largest = cert(parts[::-1])
    tests["limit"] = [largest["status"], list(ps.verify(*args, largest))]
    assert len(parts) == 24 and sum(len(xx) for _, xx in parts) == 512
    bad = {}
    for name, rows in dict(long=[list(range(-L, -L+513))], extra=[[0,1]]*25, short=[[0]],
                           same=[[1,1]], reverse=[[1,0]], unordered=[[0,2,1,3]],
                           huge=[[-L,L+1]], negative=[[-L-1,1]], bool_tick=[[-L,False]],
                           float_tick=[[0.,1]]).items():
        bad[name] = rejects(args, dict(cert([]), cuts=[dict(column=c, ticks=r) for r in rows]))
    obj = deepcopy(largest)
    obj["cuts"][0]["ticks"].append(start+1)
    bad["total_513"] = rejects(args, obj)
    standard = cert([(c, [-L,0])])
    for name, col in dict(big=[-CAP-1,0], zero=[0,0], switch=[1,0], shape=[-1],
                          bool_col=[-1,False], float_col=[-1.,0], wrong_type=(-1,0)).items():
        obj = deepcopy(standard)
        obj["cuts"][0]["column"] = col
        bad[name] = rejects(args, obj)
    for name, patch in dict(version=dict(version="other"), narrow=dict(interval=[1/D,.5]),
                            status=dict(status="unknown"), missing=dict(cuts=[])).items():
        bad[name] = rejects(args, dict(standard, **patch))
    bad["new_observation"] = rejects(([0],[0],0), standard)
    bad["noise_increased"] = rejects(([-1],[0],1), standard)
    info = list(ps.verify(*args, dict(standard, lp_calls=-1, endpoint_evals="x")))
    boolean = list(ps.verify(*args, dict(standard, interval=[False,.5])))
    assert info == boolean == [0.,.5]
    return dict(cell_sets=counts, accepted=tests, rejected=bad, fake_cost=info,
                bool_as_zero=boolean, segments_one_column=511, segments_24_columns=488)


def inner_peak(ref, table):
    # Ground truth d=0. The endpoint-only test would reject a feasible whole interval.
    y, z, eps = ref.samples(1, 0, [-G//4, G//4])
    c = [-1, 0, -1, 0, 1, 0]
    t = [at_tick(table, c, i) for i in (-L, 0, L)]
    lhs = Q(z[1])-Q(y[0])-Q(y[-1])-3*Q(eps)
    ends, bound = rhs(c, t[0], t[2], 2*L)
    assert ends < lhs < bound
    bad = rejects((y,z,eps), cert([(c, [-L,L])]))
    assert bad == "unproved cut"
    return dict(y=y, z=z, eps=eps, column=c, T=t, lhs=float(lhs),
                endpoints_only=float(ends), with_bend=float(bound), verdict=bad)


def walk_limit():
    # Both coefficients negative => zero T everywhere. Tune ideal width to sqrt(2) ticks.
    args = ([-2*spatial(0)-B/D**2], [0], 0)
    c = [-1,-1]
    checked = []
    for sign in [-1,1]:
        for budget in [0,1,2,3,511,512]:
            col = pr.Column(*pr.inputs(*args), c)
            nodes = ps._walk(col, sign*L, -sign*L, budget)
            assert len(col.values) <= budget
            # After first step x is cached. The loop still reserves two free slots.
            expected = 0 if budget < 2 else max(2, budget - 1)
            assert len(nodes) == max(1, expected) and len(col.values) == expected
            if budget >= 2:
                obj = cert([(c, sorted(nodes))])
                assert list(ps.verify(*args, obj)) == obj["interval"]
            checked.append([sign,budget,len(col.values),len(nodes)-1])
    return checked


def own_cases(ref):
    # Include noiseless, out-of-range and nonbinary truth where equality is analytical.
    for f in [0., 1., .5]:
        yield "constant", [f], [f], 0., [Q(-1,2), Q(1,3), Q(1,2)]
    yield "saturated_noise", [-.125], [.125], .125, [Q(-1,2), Q(1,2)]
    yield "period1_box_null", [.5]*17, [.5]*17, 0., [Q(-1,2), Q(1,7), Q(1,2)]
    # f=1 outside [-17,17] and zero inside: no kernel box gets closer than 8.
    yield "outer_tail", [0.]*17, [0.]*17, float(TAIL), [Q(-1,2), Q(1,2)]
    # Even cosine term gives identical data for +/-1/3 with a single nonconstant f.
    for m in (4, 8):
        for scale in [Q(10,1000), Q(15,1000), Q(19,1000)]:
            rows = [[float(Q(1,2) + scale*(-1 if i%2 else 1)/divisor)
                     for i in range(-m, m+1)] for divisor in (1,2)]
            yield "ambiguous", *rows, 2**-50, [Q(-1,3),Q(1,3)]
    # Entire contrast sweep used to stress both production budgets, not just saturated cases.
    for m in (1,4):
        for q in range(4,10):
            y = [.5+2**(-q)*[0,1,0,-1][i%4] for i in range(-m,m+1)]
            yield "weak", y,y,1/1024,[Q(0)]
    for name, m, jumps, shifts in [
        ("tiny", 0, [0], [-G//2, 973]),
        ("outside_right", 8, [8*G+3*G//4], [-G//2, 733, G//2]),
        ("outside_left", 4, [-4*G-3*G//4], [-G//2, -777, G//2]),
        ("pulse", 1, [-G//4,G//4], [-G//2, 0, 1, G//2]),
        ("irregular", 8, [j*G//16 for j in (-143,-109,-95,-92,-68,-21,-6,1,32,71,94,121,135)],
         [-G//2,-411,0,1023,G//2]),
        ("thin", 4, [j*G//8+r for j in range(-37,38) for r in (0,2)], [-243]),
    ]:
        for dg in shifts:
            noise = Q(1,8192) if dg%2 and m>1 else Q(0)
            yield name, *ref.samples(m,dg,jumps,noise), [Q(dg,G)]


def run_cases(ref, table):
    results = []
    for name,y,z,eps,ds in own_cases(ref):
        obj = json.loads(json.dumps(ps.certify(y,z,eps), allow_nan=False))
        bounds = ps.verify(y,z,eps,obj)
        lo,hi = map(Q,bounds)
        assert all(lo<=d<=hi for d in ds) and obj["status"] != "conflict"
        edges, slacks = [], []
        for cut in obj["cuts"]:
            c, nodes = cut["column"], cut["ticks"]
            assert 0 < sum(map(abs, c)) <= CAP
            vals = [at_tick(table, c, k) for k in nodes]
            lhs = sum(q*Q(x) for q,x in zip(c,y+z))-sum(map(abs,c))*Q(eps)
            for j,(a,b) in enumerate(zip(nodes,nodes[1:])):
                _, limit = rhs(c, vals[j], vals[j+1], b-a)
                assert lhs > limit
                slacks.append(lhs-limit)
            edges.append((nodes[0],nodes[-1]))
        assert hull(edges) == (obj["status"], list(bounds))
        assert len(edges)<=obj["lp_calls"]<=24
        assert len(slacks)+len(edges)<=obj["endpoint_evals"]<=512
        for d, p, x in product(ds, [-.8, -.5, 0., .125, .5, .9], [-.75,0.,.25,.5]):
            projected = Q(ps.project(p,bounds))
            step = Q(ps.safe_step(x,p,bounds))
            assert abs(projected-d) <= abs(Q(p)-d)
            assert abs(step-d) <= abs(Q(x)-d) and abs(step-Q(x)) <= abs(Q(p)-Q(x))
        results.append(dict(name=name, truth=list(map(str, ds)), y=y,z=z,eps=eps,
                            interval=list(bounds), status=obj["status"], lp=obj["lp_calls"],
                            evals=obj["endpoint_evals"], segments=len(slacks),
                            min_margin=float(min(slacks)) if slacks else None))
    return results


def edges_and_types():
    typed = {}
    for x in [np.int64(1),np.uint64(1),np.float16(.25),np.float32(.5),
              np.float64(.125),np.longdouble(.75), 2**200, 5e-324, sys.float_info.max, Q(1,3)]:
        a,b = pr.number(x).as_integer_ratio()
        assert type(a) is type(b) is int
        typed[type(x).__name__ + ":" + str(x)] = [type(a).__name__,type(b).__name__]
    invalid = {}
    for name, x in [("nan", float("nan")), ("inf", inf), ("neg_inf", -inf),
                    ("bool", False), ("numpy_bool", np.bool_(True)), ("none", None)]:
        invalid[name] = rejects(([x],[0],0), cert([]))
    for name, args in dict(even=([0]*2,[0]*2,0), long=([0]*19,[0]*19,0),
                           negative=([0],[0],-5e-324), mismatch=([0],[0]*3,0)).items():
        invalid[name] = rejects(args, cert([]))
    d = Q(1,3)
    limits = ps.verify([.5],[.5],0,cert([]))
    project_diff = abs(Q(ps.project(d, limits))-d)
    step_diff = abs(Q(ps.safe_step(d, .5, limits))-d)
    assert project_diff == step_diff == Q(1, 3*2**54)
    try:
        ps.project(10**400, limits)
    except OverflowError:
        huge = "OverflowError"
    else:
        huge = "returned"
    return dict(typed=typed, reject=invalid, exact_one_third_error=str(project_diff),
                huge_integer=huge, full_step_from_outside=ps.safe_step(.75,0.,limits))


def step_failure():
    y = [.375,.5,.625]
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        try:
            ps.certify(y,y,Q(np.int64(1), np.int64(131072)))
        except ValueError as e:
            reason = str(e)
        else:
            raise AssertionError("expected pinned search failure")
    assert reason == "isqrt() argument must be nonnegative"
    clean = ps.certify(y,y,Q(1,131072))
    limits = ps.verify(y,y,Q(1,131072),clean)
    assert clean["status"] != "conflict" and limits[0] <= 0 <= limits[1]
    return dict(reason=reason, warnings=sorted(set(str(w.message) for w in log)),
                normalized_replay=list(limits))


def main():
    assert __debug__, "do not disable assertions"
    assert (pr.D,pr.S,pr.H,pr.LIMIT,pr.MASS,pr.MAX_LP,pr.MAX_EVAL,pr.BEND,pr.TAIL) == (
            D,S,H,L,CAP,24,512,B,TAIL)
    table = pr.kernel()
    ref = Reference()
    results = dict(versions=[platform.python_version(),np.__version__,scipy.__version__],
                   kernel=ref.check(table), columns=compare_columns(table),
                   thresholds=near_threshold(table), certificates=partitions(),
                   walk=walk_limit(), peak=inner_peak(ref,table), types=edges_and_types(),
                   overflow_error_path=step_failure())
    print("Independent table, sums, thresholds, partitions, integral peak and API checks complete",
          flush=True)
    cases = results["examples"] = run_cases(ref, table)
    summary = results["summary"] = dict(examples=len(cases),
        bounded=sum(i["status"]=="bounded" for i in cases),
        midpoint_truths=sum(Q(i["truth"][0]).denominator == G for i in cases),
        replayed_segments=sum(i["segments"] for i in cases),
        comparisons=24*sum(len(i["truth"]) for i in cases),
        exhausted_lp=sum(i["lp"]==24 for i in cases),
        exhausted_evals=sum(i["evals"]==512 for i in cases))
    print(summary)
    peak = psutil.Process().memory_info().peak_wset
    print("Python peak working set, bytes",peak)
    assert peak < 500_000_000
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    path = HERE / "checks.json"
    if sys.argv[1:] == ["--record"]:
        path.write_text(text, encoding="utf8", newline="\n")
    else:
        assert path.read_text(encoding="utf8") == text, "pinned run changed"


if __name__ == "__main__":
    main()
