"""Two rounds of LP without any order branches. Replay needs only the standard library."""
from fractions import Fraction as F
from time import perf_counter
import json
import sys

from capacity import strengthened, extremes
from model import require
from scenes import suite, witness
from check import HERE, pack, unpack, summary, verify


def core(cert):
    return {"proof": {"core": cert["proof"]["core"]}, "witnesses": []}


def propagated(case, previous):
    cert = core(unpack(previous))
    m = strengthened(case)
    result = verify(m, cert)
    if result["status"] == "empty":
        return None
    return strengthened(case, result["bounds"]["core"])


def generate():
    from solver import Search
    from run import js, csv_bytes, save
    original = json.loads((HERE/"capacity_proofs.json").read_bytes())
    data, times, scores = {}, [], {}
    for case, gen in suite():
        t = perf_counter()
        m = propagated(case, original[case.name])
        if m is None:
            continue
        search = Search(m, witness(m, gen))
        for p in extremes(m):
            search.points[p[0]] = p
        t1 = perf_counter()
        pair = [search.root(sign, False)[0] for sign in (1, -1)]
        cert = {"proof": {"twice": pair}, "witnesses": [list(map(str, x)) for x in search.points.values()]}
        data[case.name] = pack(cert)
        scores[case.name] = summary(verify(m, unpack(data[case.name])))
        times.append(dict(scene=case.name, extra=m.extra_count, verify_and_prepare_s=round(t1-t, 6),
                          lp_and_check_s=round(perf_counter()-t1, 6), lp=search.count["lp"]))
        print(case.name, scores[case.name]["outer"], scores[case.name]["attained"])
    save({"second_proofs.json": js(data), "second_bounds.json": js(scores),
          "second_timing.csv": csv_bytes(times)}, True)


def main():
    original = json.loads((HERE/"capacity_proofs.json").read_bytes())
    data = json.loads((HERE/"second_proofs.json").read_bytes())
    scores = json.loads((HERE/"second_bounds.json").read_bytes())
    for case, _ in suite():
        m = propagated(case, original[case.name])
        if m is None:
            require(case.name not in data, "empty branch")
            continue
        cert = unpack(data[case.name])
        require(all("fork" not in node and not node.get("cuts")
                    for node in cert["proof"]["twice"]), "non-root certificate")
        require(summary(verify(m, cert)) == scores[case.name], "bad feedback")
        print(case.name, scores[case.name]["outer"])


if __name__ == "__main__":
    generate() if sys.argv[1:] == ["--create"] else main()
