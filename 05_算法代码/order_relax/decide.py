"""End-to-end no-branch decisions with no supplied witnesses or generated labels."""
import csv
from fractions import Fraction as F
import io
import json
import sys
from time import perf_counter
from api import certify, replay, problem
from check import HERE, pack, unpack
from model import require
from scenes import suite


def items():
    for case, _ in suite():
        q = [F(1, 2)]
        if case.name in ("AB2", "edge32"):
            q += [F(4, 5), F(21, 25), F(1)]
        if case.name in ("AB3", "third32"):
            q += [F(21, 25)]
        for b in q:
            yield case.name+"_"+str(b), case, [(F(), F(1), F(), b)]
        if case.name == "edge32":
            terms = [(F(2*k, 5), F(1, 3), F(), F(1, 2)) for k in (-1, 0, 1)]
            yield "edge32_three_points", problem(case.views, case.L, case.H, terms), terms


def decisions(create=False):
    proofs_path = HERE/"decisions.json"
    records = {} if create else json.loads(proofs_path.read_bytes())
    results, times = [], []
    for label, case, queries in items():
        if create:
            t = perf_counter()
            _, cert = certify(case, queries, nodes=0)
            times.append((label, round(perf_counter()-t, 6)))
            records[label] = pack(cert)
        cert = unpack(records[label])
        require(all("fork" not in p and not p.get("cuts") for part in cert.values()
                    for pair in part["proof"].values() for p in pair), "must be root-only")
        r = replay(case, queries, cert)
        lo, hi = r.get("risk_outer", ("", ""))
        a, b = r.get("attained", ("", ""))
        results.append((label, r["feasibility"], r["action"], lo, hi, a, b))
        print(*results[-1])

    def out(name, headings, rows):
        f = io.StringIO()
        w = csv.writer(f, lineterminator="\n")
        w.writerow(headings.split())
        w.writerows(rows)
        if create:
            with (HERE/name).open("xb") as g:
                g.write(f.getvalue().encode())
        else:
            require((HERE/name).read_bytes() == f.getvalue().encode(), name)
    out("decisions.csv", "example feasibility action outer_low_m2 outer_high_m2 witnessed_low_m2 witnessed_high_m2", results)
    if create:
        out("decision_time.csv", "example wall_s", times)
        with proofs_path.open("xb") as f:
            f.write((json.dumps(records, indent=2, sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    decisions(sys.argv[1:] == ["--create"])
