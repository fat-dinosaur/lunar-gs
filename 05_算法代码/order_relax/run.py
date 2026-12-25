"""Build the original registered certificates. Default mode never writes."""
import csv
import io
import json
import platform
import sys
from time import perf_counter

from solver import Search, np
import scipy
from check import HERE, verify
from check import pack, summary, unpack
from model import Model, require
from scenes import suite, witness


def js(x):
    return (json.dumps(x, indent=2, sort_keys=True)+"\n").encode()


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def save(result, create):
    for name, blob in result.items():
        if create:
            with (HERE/name).open("xb") as f:
                f.write(blob)
        else:
            require((HERE/name).read_bytes() == blob, "replay differs: "+name)


def evaluate():
    proofs, bounds, stats, times = {}, {}, [], []
    for case, source in suite():
        start = perf_counter()
        m = Model(case)
        initial = witness(m, source)
        n = len(case.views[0].mass)
        search = Search(m, initial)
        built = perf_counter()
        cert = search.generate(n <= 4)
        elapsed = perf_counter()-built
        encoded = pack(cert)
        v = verify(m, unpack(encoded))
        proofs[case.name] = encoded
        bounds[case.name] = summary(v)
        enum = cert["proof"].get("enum")
        stats.append(dict(scene=case.name, pixels=n, views=len(case.views), events=m.n, variables=len(m.bounds),
                          shuffles=m.shuffles, unresolved_pairs=len(m.band), known_covers=len(m.links),
                          enum_orders=len(enum[0]["orders"]) if enum else None, **search.count))
        times.append(dict(scene=case.name, prepare_s=round(built-start, 6),
                          **{k+"_s": v for k, v in search.times.items()},
                          generate_s=round(elapsed, 6), combined_s=round(perf_counter()-start, 6)))
        print(case.name, v["status"], bounds[case.name]["outer"]["branch"], bounds[case.name]["attained"],
              flush=True)
    return {"proofs.json": js(proofs), "bounds.json": js(bounds), "work.csv": csv_bytes(stats)}, times


if __name__ == "__main__":
    create = sys.argv[1:] == ["--create"]
    result, times = evaluate()
    if create:
        result["timing.csv"] = csv_bytes(times)
        result["versions.json"] = js(dict(python=platform.python_version(), numpy=np.__version__,
                                          scipy=scipy.__version__, threads=1))
    save(result, create)
