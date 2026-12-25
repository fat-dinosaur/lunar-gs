"""Follow-up LP runs. Use previously archived primal points, never their bounds."""
from run import Search, csv_bytes, js, save
from check import HERE, summary, verify, unpack, pack
from capacity import strengthened, extremes
from scenes import suite, witness
from fractions import Fraction as F
from time import perf_counter
import json
import sys


def trial():
    old = json.loads((HERE/"proofs.json").read_bytes())
    info, data, rows, times = {}, {}, [], []
    for case, gen in suite():
        start = perf_counter()
        m = strengthened(case)
        s = Search(m, witness(m, gen))
        for v in unpack(old[case.name])["witnesses"]:
            x = tuple(map(F, v))
            s.points[x[0]] = x
        for x in extremes(m):
            s.points[x[0]] = x
        prepared = perf_counter()
        # The same 15-node cap suffices as an additional stress even for small examples.
        proof = {"core": [s.root(k, False)[0] for k in (1, -1)]}
        core = perf_counter()
        proof["branch"] = [s.branch(k, 15) for k in (1, -1)]
        ends = sorted(s.points)
        keep = ends if len(ends) <= 2 else [ends[0], ends[-1]]
        cert = dict(proof=proof, witnesses=[list(map(str, s.points[h])) for h in keep])
        data[case.name] = pack(cert)
        info[case.name] = summary(verify(m, unpack(data[case.name])))
        times.append(dict(scene=case.name, prepare_s=round(prepared-start, 6),
                          two_lp_s=round(core-prepared, 6), total_s=round(perf_counter()-start, 6)))
        rows.append(dict(scene=case.name, extra=m.extra_count, **s.count))
        print(case.name, m.extra_count, info[case.name]["outer"], info[case.name]["attained"])
    return {"capacity_proofs.json": js(data), "capacity_bounds.json": js(info),
            "capacity_work.csv": csv_bytes(rows)}, times


if __name__ == "__main__":
    create = sys.argv[1:] == ["--create"]
    outputs, times = trial()
    if create:
        outputs["capacity_timing.csv"] = csv_bytes(times)
    save(outputs, create)
