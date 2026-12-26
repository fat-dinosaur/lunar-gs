"""R053 audit entry point. Read only two pinned JSON blobs, not author executables."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess

from bounds import S, Z, require, show, RHO, I, rational
from cert import solve, contract

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = "18355a4d273826c832974fbc91ccd5380c54db74"
INPUTS = {"roots.json": "2e345524116c7b80aa4deb482051886d7df1c353",
          "verification.json": "3019ca0d0edcf792ff533859f2808f694016f2df"}


def read(name):
    spec = REV+":01_基础知识/psf_optimum/"+name
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", *args], cwd=ROOT)
    require(git("rev-parse", spec).decode().strip() == INPUTS[name], "input blob")
    data = git("show", spec)
    return json.loads(data), hashlib.sha256(data).hexdigest()


def edges(v):
    return [(x-y).absolute().div(2) for x, y in zip(v, v[1:])]


def smallest(v):
    return I(min(t.lo for t in v), min(t.hi for t in v))


def inside(t, ref):
    require(Fraction(ref[0])*S <= t.lo <= t.hi <= Fraction(ref[1])*S, "not enclosed by published interval")


def independent():
    rows = []
    for n in (4, 5):
        for den in (8, 3, 2):
            a = rational(1, den)
            center = solve(n, a)
            v, checks = contract(center, n, a)
            star = smallest([t.absolute() for t in v])
            # Compare the independent interval evaluations of the two algebraic forms.
            h = [t.absolute() for t in v]
            for e, x, y in zip(edges(v), h, h[1:]):
                require(e.overlaps((x+y).div(2)) and e.hi >= star.lo, "frame floor")
            require(star.lo > 0, "positive guarantee")
            rows.append(dict(den=den, center_units=center, M_star=show(star), **checks))
    return rows


def check_author(m, seed, published):
    n = 2*m+1
    audit, values, results = {}, {}, {}
    keys = ["opposed", "aligned"]+(["opposed_1_4", "opposed_1_8"] if m in (4, 8) else [])
    require(set(seed) == set(keys), "missing family")
    for tag in keys:
        den = int(tag[-1]) if "_1_" in tag else 2
        aligned = tag == "aligned"
        require(all(type(t) is int for t in seed[tag]), "noninteger center")
        x = [v*(S//10**30) for v in seed[tag]]
        v, audit[tag] = contract(x, n, rational(1, den), aligned)
        values[tag] = v
        if den == 2:
            for value, interval in zip(v, published[tag+"_2y_minus_1"], strict=True):
                inside(value, interval)
        if not aligned:
            h = [t.absolute() for t in v]
            require(all(k == m or t.lo > h[m].hi for k, t in enumerate(h)), "central frame gap")
            label = "M_frame" if den == 2 else f"M_frame_1_{den}"
            inside(smallest(h), published[label])
            results[label] = show(smallest(h))
        bad = x.copy()
        bad[m] += S//10**8
        try:
            contract(bad, n, rational(1, den), aligned)
        except ArithmeticError as e:
            require(str(e) == "failed contraction", "negative control reason")
        else:
            raise ArithmeticError("accepted altered knot")
    ea, es = (edges(values[t]) for t in ("opposed", "aligned"))
    for e in (ea, es):
        require(e[m-1].overlaps(e[m]), "central tie check")
        require(all(i in (m-1, m) or t.lo > max(e[m-1].hi, e[m].hi) for i, t in enumerate(e)),
                "noncentral gap")
    require(ea[m].lo > es[m].hi, "central branch")
    for label, e in (("M", ea), ("M_aligned", es)):
        inside(smallest(e), published[label])
        results[label] = show(smallest(e))
    mix = smallest([(18*y-7*x).div(25) for x, y in zip(ea, es, strict=True)]
                   +[(7*z.absolute()).div(25) for z in values["opposed"]])
    require(mix.lo > Fraction(published["aligned_with_frame_difference_lower"])*S > S//100,
            "mixture bound")
    results["mix"] = show(mix)
    return dict(proved=results, contractions=audit, rejected_bad_knots=len(keys))


def run():
    own = independent()
    roots, h1 = read("roots.json")
    refs, h2 = read("verification.json")
    records = {str(m): check_author(m, roots[str(m)], refs[str(m)]) for m in (1, 2, 4, 8)}
    return dict(snapshot=REV, blobs=INPUTS, inputs_sha256={"roots": h1, "verification": h2},
                S=S, radius_units=RHO, normalization=show(Z, 36),
                fresh=own, published_centers=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace only the R053 audit.json")
    args = parser.parse_args()
    data = run()
    payload = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode("utf-8")
    path = HERE/"audit.json"
    if args.write:
        path.write_bytes(payload)
    require(payload == path.read_bytes(), "audit replay")
    records = data["published_centers"]
    all_rows = data["fresh"]+[r for m in records.values() for r in m["contractions"].values()]
    print("replay SHA-256", hashlib.sha256(payload).hexdigest())
    print("roots", len(all_rows), "negative", sum(m["rejected_bad_knots"] for m in records.values()))
    print("max q", max(t["q_upper"] for t in all_rows), "max eta", max(t["eta_upper"] for t in all_rows))
    for m, row in records.items():
        print(m, row["proved"])


if __name__ == "__main__":
    main()
