"""R052. Reconstruct E017 from exported bytes, without project imports."""
from collections import defaultdict, namedtuple
import csv
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, isfinite, log2, sqrt
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDS = ROOT / "06_实验与结果/records/E017"
REPL = ROOT / "06_实验与结果/replication/E017"
METHODS = ("sample", "surface", "moment_gauss", "positive2", "positive3", "positive5",
           "signed2", "signed3", "signed5", "inv_cubic4", "inv_high10")
H = (0.5, 0.25, 0.125, 0.0625, 0.03125)
MODES = ("full", "true_value", "true_j", "oracle")
R = namedtuple("R", "surface camera phase v j low high a b support minimum negative diagnostics")
DIAG = ("tangent_mass","condition","steps","residual","derivative_residual","constant","constant_jvp")
T = namedtuple("T", "t energy step err bias tangent nonlinear")


def require(test, message="inconsistent public data"):
    if not test:
        raise ValueError(message)


def check_hashes():
    meta = json.loads((RECORDS / "manifest.json").read_bytes())
    receipt = json.loads((REPL / "receipt.json").read_bytes())
    for folder, hashes in ((RECORDS, meta["outputs"]), (ROOT, meta["inputs"]), (ROOT, receipt["sources"])):
        for name, digest in hashes.items():
            require(sha256((folder/name).read_bytes()).hexdigest() == digest, name)
    return receipt


def table(receipt, name):
    path = REPL / "raw_tables"
    meta = json.loads((path / "tables.json").read_bytes())[name]
    h, header, count = sha256(), None, 0
    for p in meta["parts"]:
        blob = (path / p["name"]).read_bytes()
        require(sha256(blob).hexdigest() == p["sha256"])
        heading, lines = blob.split(b"\n", 1)
        if header is None:
            header = heading
            h.update(heading + b"\n")
        require(header == heading and lines.count(b"\n") == p["rows"])
        h.update(lines)
        count += p["rows"]
        yield from csv.DictReader(blob.decode("ascii").splitlines())
    require(count == meta["rows"] and h.hexdigest() == meta["sha256"] == receipt["outputs"][name])


def location(row):
    return (row["method"], int(row["area"]), int(row["motion"]), float(row["h"]),
            int(row["surface"]), int(row["camera"]), int(row["phase"]))


def load():
    receipt = check_hashes()
    rows, truth = {}, {}
    for row in table(receipt, "trials.csv"):
        key = location(row)
        require(key not in rows and not row["failure"], f"missing or duplicate {key}")
        m, a, f, h, s, c, p = key
        values = tuple(float(row[k]) if row[k] else None for k in
                       ("target","derivative","low","high","estimate","response","active","minimum","negative"))
        require(all(isfinite(v) for v in values if v is not None))
        require(all((v is not None) == (a == 1 and f == 0) for v in values[2:4]))
        require(truth.setdefault(key[1:],values[:4]) == values[:4], "truth changed by method")
        rows[key] = R(s, c, p, *values, {k:abs(float(row[k])) for k in DIAG})
    require(set(rows) == set(product(METHODS,range(2),range(3),H,range(3),range(3),range(8))))
    layers = defaultdict(list)
    for key, r in rows.items():
        layers[key[:4]].append(r)
    fd = {}
    for row in table(receipt, "fd.csv"):
        key = location(row)
        require(key not in fd and key[4:] == (1,2,2) and not row["failure"])
        y = rows[key].b
        diff = abs(float(row["fd"]) - y)
        require(y == float(row["response"]) and diff == float(row["error"]))
        fd[key] = diff
    require({k[:4] for k in fd} == set(layers))
    return layers, {m:max(v for k,v in fd.items() if k[0] == m) for m in METHODS}


def rms(x):
    return sqrt(fsum(v*v for v in x) / len(x))


def layer(records):
    require(len(records) == 72)
    value = [r.a-r.v for r in records]
    slope = [r.b-r.j for r in records]
    return dict(value=rms(value), derivative=rms(slope),
                stalled=sum(abs(r.j)>1e-10 and r.b==0 for r in records),
                diagnostics={k:max(r.diagnostics[k] for r in records) for k in DIAG},
                worst_value=max(map(abs,value)), worst_derivative=max(map(abs,slope)),
                reversed=sum(abs(r.j)>1e-10 and r.b*r.j<0 for r in records),
                nearzero=sum(abs(r.j)<=1e-10 for r in records),
                support=median(r.support for r in records),
                support_range=[min(r.support for r in records),max(r.support for r in records)],
                minimum=min(r.minimum for r in records), negative=max(r.negative for r in records))


def estimate(group, t, mode):
    # t * energy * ((d-t)/t) = sum Jhat * (offset + t*(J-Jhat) + remainder).
    require(len(group) == 8 and {r.phase for r in group} == set(range(8)))
    terms = []
    for r in group:
        j = r.j if mode in ("true_j", "oracle") else r.b
        a = r.v if mode in ("true_value", "oracle") else r.a
        observed = r.high if t > 0 else r.low
        terms.append((j*j, j*(observed-a), j*(r.v-a), t*j*(r.j-j), j*(observed-r.v-t*r.j)))
    energy, numerator, bias, tangent, rest = map(fsum, zip(*terms))
    require(energy > 1e-20, "insufficient derivative energy")
    step = numerator / energy
    parts = (bias/(energy*t), tangent/(energy*t), rest/(energy*t))
    err = step/t - 1
    require(isclose(err,fsum(parts),abs_tol=3e-14,rel_tol=1e-14))
    return T(t, energy, step, err, *parts)


def inversions(layers):
    calculated = {}
    for method, mode, h, s, c, sign in product(METHODS,MODES,H,range(3),range(3),(-1,1)):
        group = [r for r in layers[method,1,0,h] if r.surface == s and r.camera == c]
        calculated[method,mode,h,s,c,sign] = estimate(group, sign*0.02*h, mode)
    seen, deltas = set(), defaultdict(float)
    with (RECORDS/"trials.csv").open(encoding="ascii",newline="") as source:
        for r in csv.DictReader(source):
            key = (r["method"],r["mode"],float(r["h"]),int(r["surface"]),int(r["camera"]),int(r["sign"]))
            require(key not in seen and not r["failure"])
            seen.add(key)
            calc = calculated[key]
            require(int(r["reversed"]) == (calc.step * calc.t <= 0))
            for name,val in dict(target=calc.t,energy=calc.energy,step=calc.step,rel=abs(calc.err)).items():
                delta = abs(val - float(r[name]))
                deltas[name] = max(deltas[name], delta)
                require(delta < 5e-14, f"{key}, {name}, {delta}")
    require(seen == set(calculated))
    return calculated, dict(deltas)


def describe(steps, method, mode, h=None):
    keys = [k for k in steps if k[:2] == (method,mode) and (h is None or k[2] == h)]
    worst = max(keys, key=lambda k:abs(steps[k].err))
    return dict(count=len(keys), reversed=sum(steps[k].step * steps[k].t <= 0 for k in keys),
                median=median(abs(steps[k].err) for k in keys), max=abs(steps[worst].err),
                fail25=sum(abs(steps[k].err)>=0.25 for k in keys), worst=list(worst[2:]))


def analyze():
    layers, fd = load()
    steps, deltas = inversions(layers)
    raw = {k:layer(v) for k,v in layers.items()}
    stats = {}
    for m in METHODS:
        series = [raw[m,1,0,h] for h in H]
        # Equally spaced log2(h), so the OLS slope uses only outer two end values.
        orders = {k:log2(series[-3][k]/series[-1][k])/2 for k in ("value","derivative")}
        worst = describe(steps,m,"full")["worst"]
        means = {mode:describe(steps,m,mode) for mode in MODES}
        parts = {mode:steps[m,mode,*worst]._asdict() for mode in MODES}
        stats[m] = dict(orders=orders, fd=fd[m], primary=series, inversions=means, worst=parts,
                        by_h=[describe(steps,m,"full",h) for h in H])
    p = stats["positive5"]
    fine = {m:stats[m]["primary"][-1]["derivative"] for m in METHODS}
    ratio = fine["positive5"]/fine["signed5"]
    controls = {k: max(p["fd"],fd[k])<=1e-6 and
                (ratio<=2 if k=="signed5" else fine["positive5"]<fine[k])
                for k in ("sample","surface","moment_gauss","positive3","inv_cubic4","signed5")}
    gates = [p["fd"]<=1e-6 and p["orders"]["value"]>=5.5 and p["orders"]["derivative"]>=4.5,
             all(controls.values()),
             p["inversions"]["full"]["reversed"]==0 and p["inversions"]["full"]["max"]<.25]
    return dict(gates=gates, controls=controls, ratio=ratio, deltas=deltas, methods=stats), raw, steps, layers


def _close(x,y,absolute=1e-14):
    return isclose(x,y,rel_tol=2e-14,abs_tol=absolute)


def crosscheck(result, raw, steps):
    """Compare all declared summary layers to the independent calculation."""
    report = json.loads((RECORDS/"summary.json").read_bytes())
    require((report["n"],report["fd"],report["spacing"]) == (23760,330,list(H)))
    require([report["main"][f"h{i}"] for i in (1,2,3)] == result["gates"])
    require(report["main"]["controls"] == result["controls"])
    require(set(report["methods"]) == set(report["steps"]) == set(METHODS))
    for m in METHODS:
        summary = report["methods"][m]
        require(summary["eligible"] and summary["fd_valid"]==30 and
                summary["fd_max"]==result["methods"][m]["fd"])
        for f,a in product(range(3),range(2)):
            layer_summary = summary["layers"][f"{f}_{a}"]
            series = [raw[m,a,f,h] for h in H]
            for item,stored in zip(series,layer_summary["levels"],strict=True):
                expected = dict(value=item["value"], response=item["derivative"],
                                max_value=item["worst_value"], max_response=item["worst_derivative"],
                                active_min=item["support_range"][0], active_max=item["support_range"][1],
                                minimum=item["minimum"], stalled=item["stalled"], reversed=item["reversed"],
                                near_zero=item["nearzero"], n=72, failures=0, negative=item["negative"],
                                **item["diagnostics"])
                require(stored == expected, f"summary layer mismatch: {m}, {a}, {f}")
            require(layer_summary["reversed"] == sum(x["reversed"] for x in series))
            require(layer_summary["near_zero"] == sum(x["nearzero"] for x in series))
            require(layer_summary["failures"]==0)
            for k,source in (("value","value"),("derivative","response")):
                rate = log2(series[-3][k]/series[-1][k])/2
                require(_close(rate,layer_summary["rates"][source]))
        for mode in MODES:
            s = report["steps"][m][mode]
            whole = result["methods"][m]["inversions"][mode]
            require(s["n"]==90 and s["wrong_or_zero"]==whole["reversed"] and
                    _close(s["worst"],whole["max"]))
            require(s["pass90"] == (whole["reversed"]==0 and whole["fail25"]==0))
            for h,level in zip(H,s["levels"],strict=True):
                test = describe(steps,m,mode,h)
                require(level["n"]==18 and level["failed"]==0 and
                        level["wrong_or_zero"]==test["reversed"] and
                        _close(level["median"],test["median"]) and _close(level["worst"],test["max"]))


def margins(method, steps, layers):
    """Sharp symmetric infinity-norm budget for unchanged estimates, per sample."""
    radii, counts, changed, opposite = [], defaultdict(int), defaultdict(int), []
    for key, item in steps.items():
        if key[:2] != (method,"full"):
            continue
        h,s,c,sign = key[2:]
        group = [r for r in layers[method,1,0,h] if r.surface==s and r.camera==c]
        sensitivity = fsum(abs(r.b) for r in group)/item.energy
        radii.append((max(0.,item.step*sign)/sensitivity,
                      max(0.,.25-abs(item.err))*abs(item.t)/sensitivity, key[2:]))
        counts[max(("bias","tangent","nonlinear"),key=lambda k:abs(getattr(item,k)))] += 1
        no_v = steps[method,"true_value",*key[2:]]
        no_j = steps[method,"true_j",*key[2:]]
        if item.step*sign <= 0:
            opposite.append(dict(key=key[2:], bias=item.bias, tangent=item.tangent,
                                 nonlinear=item.nonlinear, true_value=no_v.err, true_j=no_j.err))
        if abs(no_v.err) < abs(item.err):
            changed["true_value"] += 1
        if abs(no_j.err) < abs(item.err):
            changed["true_j"] += 1
        if abs(item.err - item.bias) < abs(item.err - item.tangent - item.nonlinear):
            changed["remove_bias_better_than_remove_rest"] += 1
    def worst(i):
        row = min(radii,key=lambda row:row[i])
        return dict(key=row[2],radius=row[i])
    return dict(direction=worst(0),step25=worst(1),largest=dict(counts),
                improved=dict(changed),wrong=opposite)


def export():
    result, raw, steps, layers = analyze()
    crosscheck(result,raw,steps)
    short = {k:v for k,v in result.items() if k != "methods"}
    short["methods"] = {}
    for m, data in result["methods"].items():
        primary = data["primary"]
        low,high = zip(*(v["support_range"] for v in primary))
        short["methods"][m] = dict(fd=data["fd"], orders=data["orders"],
            finest=primary[-1]["derivative"], support=[min(low),max(high)],
            near_zero=sum(v["nearzero"] for v in primary),
            reversed=sum(v["reversed"] for v in primary), worst_full=data["inversions"]["full"],
            same_group_error={mode:r["err"] for mode,r in data["worst"].items()},
            terms=data["worst"]["full"], **margins(m,steps,layers))
    path = HERE / "review.json"
    text = json.dumps(short,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if path.exists():
        require(path.read_text(encoding="ascii")==text,"review drift")
    else:
        path.write_text(text,encoding="ascii",newline="\n")
    print("Verified 23760 estimates, 330 finite differences, 3960 steps, 330 layers, 220 step strata")
    print("Three gates",result["gates"])


if __name__ == "__main__":
    export()
