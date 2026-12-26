"""Read the two public Python blobs at a pinned commit; never check out or edit production."""
from pathlib import Path
from types import ModuleType
import hashlib
import json
import os
import subprocess
import sys
import warnings

for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "VECLIB"):
    os.environ[lib + "_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = "916b878342a5f4debf456828947682ae30215097"
NEW = "6a8bc27342845f3c6efb8768e7f986051b2384ad"


def load_public(rev):
    assert rev in (OLD, NEW) and "psf_displacement" not in sys.modules
    pkg = ModuleType("psf_displacement")
    pkg.__package__ = pkg.__name__
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    pkg.proof = ModuleType(pkg.__name__ + ".proof")
    pkg.proof.__package__ = pkg.__name__
    sys.modules[pkg.proof.__name__] = pkg.proof
    hashes = {}
    for module, name in [(pkg.proof, "proof.py"), (pkg, "__init__.py")]:
        spec = f"{rev}:05_算法代码/psf_displacement/{name}"
        data = subprocess.check_output(["git", "cat-file", "blob", spec], cwd=ROOT)
        hashes[name] = hashlib.sha256(data).hexdigest()
        module.__file__ = spec
        exec(compile(data, spec, "exec"), module.__dict__)
    return pkg, hashes


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def stable(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--record"], ["--original"]):
        raise SystemExit("use normal assertions and no option, --record, or --original")
    old = sys.argv[1:] == ["--original"]
    ps, hashes = load_public(OLD if old else NEW)
    import blocker as b
    import audit as a
    assert b.ps is a.ps is ps and b.proof is a.pr is ps.proof
    Q, np = a.Q, a.np
    prior, expected = read("blocker.json"), read("checks.json")
    if old:
        assert stable(b.run()) == prior
        a.main()
        print("Original public revision reproduced")
        return

    def ratio(n, d):
        return Q(np.int64(n),np.int64(d))

    y = [.375,.5,.625]
    inputs = dict(noiseless_one=([Q(np.int64(1))],[1.],0),
                  noisy_zero=([0],[0],ratio(1,1000)),
                  automatic_lost_endpoints=(y,y,ratio(17,283)),
                  automatic_false_conflict=(y,[.4116,.4116,.5884],ratio(1,10000)))
    fixed = b.run()
    details = {}
    for name, args in inputs.items():
        item = fixed[name]
        stale = b.replay(args,prior[name]["certificate"])
        assert stale == "unproved cut"
        assert item["warning_types"] == []
        if name.startswith("automatic"):
            assert item["certificate"] == prior[name]["normalized_search"]
            assert item["interval_api"] == item["accepted"] == item["certificate"]["interval"]
            assert item["certificate"]["status"] != "conflict" and item["accepted"][0] == -.5
            if name.endswith("endpoints"):
                assert item["accepted"] == [-.5,.5]
        else:
            assert item["accepted"] == "unproved cut"
        details[name] = dict(old_proof=stale, fresh=item["accepted"],
                             normalized_search=item["normalized_search"]["interval"])
    assert fixed["noiseless_one"]["np_allowance"] == prior["noiseless_one"]["plain_allowance"]
    details["new_allowance"] = fixed["noiseless_one"]["np_allowance"]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        e = ratio(1,131072)
        newcert = ps.certify(y,y,e)
        limits = list(ps.verify(y,y,e,newcert))
        assert limits == expected["overflow_error_path"]["normalized_replay"]
        assert newcert == ps.certify(y,y,Q(1,131072)) and limits[0] <= 0 <= limits[1]
        details["isqrt"] = limits
        values = [Q(np.int64(1)),ratio(1,1000),ratio(17,283),ratio(1,131072),
                  ratio(2**61+1,2**62),ratio(2**62-1,2**62),ratio(0,1),
                  Q(np.int32(11),np.int32(127)),Q(np.int16(43),np.int16(121)),
                  Q(np.int8(3),np.int8(8)),np.int64(1),np.uint64(2**64-1),
                  np.float32(.1),np.float64(.5),5e-324,sys.float_info.max]
        for v in values:
            pair, err = ps.proof.inputs([v],[v],v)
            for obj in (*pair,err):
                assert type(obj.numerator) is type(obj.denominator) is int
                assert obj == (Q(int(v)) if isinstance(v,np.integer) else b.plain(v))
        details["three_positions_per_scalar"] = len(values)

    print("Fixed revision rejected all 4 old proofs and restored the step case.", flush=True)
    ref = a.Reference()
    table = ps.proof.kernel()
    current = dict(kernel=ref.check(table), columns=a.compare_columns(table),
                   thresholds=a.near_threshold(table),certificates=a.partitions(),
                   walk=a.walk_limit(),peak=a.inner_peak(ref,table),types=a.edges_and_types(),
                   examples=a.run_cases(ref,table))
    for key, value in current.items():
        assert stable(value) == expected[key], key
    cases = current["examples"]
    record = dict(revision=NEW, sha256=hashes, rechecked=details, identical=list(current),
                  windows=len(cases), truths=sum(len(c["truth"]) for c in cases),
                  segments=sum(c["segments"] for c in cases))
    peak = a.psutil.Process().memory_info().peak_wset
    assert peak < 500_000_000
    print("Fixed comparison",record["windows"],record["truths"],record["segments"],
          "peak working set bytes",peak)
    if sys.argv[1:] == ["--record"]:
        (HERE/"correction.json").write_text(json.dumps(record,indent=2)+"\n",
                                           encoding="utf8",newline="\n")
    else:
        assert record == read("correction.json")


if __name__ == "__main__":
    main()
