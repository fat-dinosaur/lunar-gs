"""Standard-library replay. Re-solve and certify every case, including infeasibility."""
from collections import Counter
import csv
from fractions import Fraction as Q
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hull import certified, identity, require
from capture import decode
from contrast import (FIRST, OLD_ISSUES, TOL, assembly, binary, cases, exact_ok, exact_set,
                      model, package, residual, typed, witness)


def fraction_data(a):
    if isinstance(a, Q):
        return str(a)
    if hasattr(a, "_asdict"):
        return fraction_data(a._asdict())
    if isinstance(a, dict):
        return {k: fraction_data(v) for k, v in a.items()}
    if isinstance(a, (list, tuple)):
        return [fraction_data(v) for v in a]
    return a


def digest(a):
    return hashlib.sha256(json.dumps(fraction_data(a), sort_keys=True).encode()).hexdigest()


def check_types(rows, bounds, originals):
    """Check original fractions via text, binary values, and shortest decimal strings."""
    author = package(rows, bounds)
    require(package(*typed(rows, bounds, str)) == author, "fraction text")
    out = {}
    for key, conv in (("Y", float), ("T", lambda a: str(float(a)))):
        inputs = typed(rows, bounds, conv)
        answers = package(*inputs)
        rational = typed(*inputs, Q)
        for side in (0, 1):
            p, cert = originals[side]
            q = model(*rational, side)
            alt = cert if q == p else certified(q)
            witness(*rational, side, answers[side], q, alt)
            out[side, key] = alt
        if key == "Y" and bounds == (0, 1):
            box = package(*inputs, mode="float")
            if out[0, "Y"] is None:
                require(box.outer is None, "zero mass")
            else:
                require(binary(box.outer[0]) <= out[0, "Y"].r <=
                        -out[1, "Y"].r <= binary(box.outer[1]), "float outer")
    return out


def row(trial, side, p, orig, other, record, maxima, counts, special):
    require((trial, side) == (int(record["trial"]), int(record["high"])), "index")
    sign = 1-2*side
    b = assembly(p)
    cert = orig if b == p else certified(b)
    status = record["status"]
    fun, x, t = decode(len(p.c), status, record["binary64_be"])
    s = lambda r: None if r is None else float(sign*r)
    val = lambda c: None if c is None else s(c.r)
    line = dict(trial=trial, high=side, n=len(p.c), status=status, verdict="",
                original_m=val(orig), binary_lp_m=val(cert), reported_m=s(fun),
                nominal_abs_m=None, assembly_shift_m=None, returned_minus_binary_m=None,
                fun_minus_dot_m=None, eq_multiplier_m=None, eq_term_m=None, t_term_m=None,
                rows_term_m=None, sum_x_minus_one=None, max_row=None, t_violation=None,
                x_violation=None, binary_feasible_point=None, original_feasible_point=None,
                source_float_m=val(other[side, "Y"]), decimal_text_m=val(other[side, "T"]))
    def track(key, d):
        if key not in maxima or abs(d) > maxima[key][0]:
            maxima[key] = (abs(d), trial, side)
    for variant in ("Y", "T"):
        cur = other[side, variant]
        if (orig is None) != (cur is None):
            counts[variant+"_feasibility_change"] += 1
        if orig and cur:
            track(variant+"_vs_O", cur.r-orig.r)
            counts[variant+"_vs_O_over"] += int(abs(cur.r-orig.r) > TOL)
    if orig is None:
        require(fun is None and cert is None, "unexpected feasibility mismatch")
        require((status == "empty") == (p.U == 0), "early exit")
        line["verdict"] = "U0" if not p.U else "infeasible"
        return line
    require(fun is not None, "unexpected solver rejection")
    old_error = abs(float(orig.r)-float(fun))
    require((old_error > 1e-7) == (abs(orig.r-fun) > TOL), "threshold representation")
    track("vs_O", fun-orig.r)
    line["nominal_abs_m"] = old_error
    old = OLD_ISSUES.get((trial, side))
    require((old_error > 1e-7) == (old is not None), "first verdict")
    if old is not None:
        require(old == [trial, side, "depth", old_error, s(fun), str(sign*orig.r)], "first row")
    rb, ro = residual(b, x, t), residual(p, x, t)
    line.update(sum_x_minus_one=float(sum(x)-1), max_row=float(rb["row"]),
                t_violation=float(rb["t_bound"]), x_violation=float(rb["x_bound"]),
                binary_feasible_point=exact_ok(rb), original_feasible_point=exact_ok(ro))
    for label, res in (("O", ro), ("B", rb)):
        counts[label+"_exact_point"] += int(exact_ok(res))
        for k in ("mass", "row", "t_bound", "x_bound"):
            track(label+"_"+k, res[k])
    if cert is None:
        line["verdict"] = "rounded_empty"
        require(not exact_ok(rb), "strictly infeasible")
        special["rounded_empty"].append(dict(trial=trial, high=side, model=b, returned_t=t,
                                               upper_hit=b.high[0]*t, residual_B=rb))
        return line
    obj, eq, bound, terms = identity(b, cert, x, t)
    drift, numerical, reported = cert.r-orig.r, obj-cert.r, fun-obj
    require(fun-orig.r == drift+eq+bound+sum(terms)+reported, "budget")
    line.update(assembly_shift_m=s(drift), returned_minus_binary_m=s(fun-cert.r),
                fun_minus_dot_m=s(reported), eq_multiplier_m=s(cert.k), eq_term_m=s(eq),
                t_term_m=s(bound), rows_term_m=s(sum(terms)))
    for label, diff in (("assembly", drift), ("signed_lp", fun-cert.r),
                        ("fun_vs_dot", reported), ("dot_vs_binary", numerical)):
        track(label, diff)
        counts[label+"_over"] += int(abs(diff) > TOL)
    if old is not None:
        require(fun < cert.r-TOL and obj < cert.r-TOL and abs(drift) <= TOL
                and not exact_ok(rb), "adjudicate unexpected cause")
        line["verdict"] = "beyond_bound"
        counts["fixed_failed" if p.L == p.U else "window_failed" if p.L else "free_failed"] += 1
        counts["eq_dominant" if abs(eq) >= abs(sum(terms)) else "rows_dominant"] += 1
        counts["identical_LP_failed"] += int(b == p)
        counts["identical_optimum_failed"] += int(drift == 0)
    else:
        line["verdict"] = "within_exact" if exact_ok(rb) else "within_inexact"
    if old is not None and old[3] == FIRST["max_abs_m"]:
        special["largest"] = dict(trial=trial, high=side, problem_O=p, certificate_O=orig,
                                   problem_B=b, certificate_B=cert, fun=fun, dot=obj,
                                   normalized_dot=obj/sum(x), x=x, t=t,
                                   mass_from_x=sum(x)/t, mass_from_t=1/t,
                                   residual_B=rb, residual_O=ro, eq_term=eq, bound_term=bound,
                                   row_terms=terms, sum_row_terms=sum(terms), drift=drift,
                                   fun_minus_dot=reported)
    return line


def analyze():
    with (HERE/"points.csv").open(encoding="ascii", newline="") as f:
        points = list(csv.DictReader(f))
    batch = cases()
    need_n = FIRST["lp_checks"]
    require(len(points) == 2*len(batch) == need_n, "points")
    data, counts, maxima, special = [], Counter(), {}, {"rounded_empty": []}
    certs = hashlib.sha256()
    for trial, (rows, bounds) in enumerate(batch):
        original = list(exact_set(rows, bounds))
        other = check_types(rows, bounds, original)
        for side, (p, cert) in enumerate(original):
            counts["original_positive"] += int(cert is not None)
            counts["float_unrestricted_checks"] += int(bounds == (0, 1))
            certs.update(digest((trial, side, p, cert)).encode("ascii"))
            data.append(row(trial, side, p, cert, other, points[2*trial+side],
                            maxima, counts, special))
    counts.update(r["verdict"] for r in data)
    require(counts["original_positive"] == FIRST["feasible_extrema"] and
            counts["beyond_bound"] == len(FIRST["issues"]) and "largest" in special, "original")
    frequencies = {name: {"abs": float(v), "trial": k, "high": side}
                   for name, (v, k, side) in maxima.items()}
    result = dict(tallies=dict(counts), maxima=frequencies, certificates_O=certs.hexdigest(),
                  points=hashlib.sha256((HERE/"points.csv").read_bytes()).hexdigest(), **special)
    out = io.StringIO()
    w = csv.DictWriter(out, data[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return {"ledger.csv": out.getvalue().encode("ascii"),
            "proof.json": (json.dumps(fraction_data(result), indent=1, sort_keys=True,
                                     allow_nan=False)+"\n").encode("ascii")}


if __name__ == "__main__":
    files = analyze()
    for name, raw in files.items():
        path = HERE/name
        if sys.argv[1:] == ["--first"]:
            with path.open("xb") as f:
                f.write(raw)
        else:
            require(not sys.argv[1:] and path.read_bytes() == raw, name)
    summary = json.loads(files["proof.json"])
    print("586 rational comparisons, both label orders; 31 original discrepancies preserved.")
    print(summary["tallies"])
    print(summary["maxima"])
