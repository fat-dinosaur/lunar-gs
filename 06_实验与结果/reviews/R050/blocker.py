"""R050. Own feasible witnesses, pinned implementation, no data files or LP monkeypatch."""
import os
for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "VECLIB"):
    os.environ[lib + "_NUM_THREADS"] = "1"

from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "05_算法代码"))
import numpy as np
import psf_displacement as ps
from psf_displacement import proof


def plain(x):
    n, d = x.as_integer_ratio()
    return Q(int(n), int(d))


def replay(args, cert):
    try:
        return list(ps.verify(*args, json.loads(json.dumps(cert, allow_nan=False))))
    except ValueError as e:
        return str(e)


def case(args, fake=None):
    y, z, eps = args
    clean = ([plain(x) for x in y], [plain(x) for x in z], plain(eps))
    reference = ps.certify(*clean)
    float_reference = ps.certify(y if fake is None else [float(x) for x in y],
                                 [float(x) for x in z], float(eps))
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        proposed = ps.certify(*args) if fake is None else fake
        accepted = replay(args, proposed)
        direct = list(ps.interval(*args)) if fake is None else None
    rejected = replay(clean, proposed)
    return dict(certificate=proposed, accepted=accepted, interval_api=direct,
                warning_types=sorted(set(str(w.message) for w in log)),
                normalized_replay=rejected, normalized_search=reference,
                binary64_search=float_reference)


def run():
    one = Q(np.int64(1))
    # x=1, K normalized. For c=(-129,0), true dot=-129 and support=0.
    fake = dict(version="E018.displacement.1", status="bounded", interval=[1/2048, .5],
                cuts=[dict(column=[-129, 0], ticks=[-1024, 1])])
    fault = case(([one], [1.], 0), fake)
    for key, v in [("np", one), ("plain", plain(one))]:
        with warnings.catch_warnings(record=True):
            b = proof.Column(*proof.inputs([v], [1.], 0), [-129, 0])
            fault[key + "_allowance"] = str(b.allowance)
            fault[key + "_types"] = [type(k).__name__ for k in proof.number(v).as_integer_ratio()]
    zero = case(([0], [0], Q(np.int64(1), np.int64(1000))),
                dict(fake, cuts=[dict(column=[-1023, 0], ticks=[-1024, 1])]))
    # All d feasible, each witnessed by a shifted sine. See README for analytic bounds.
    y = [.375, .5, .625]
    actual = case((y, y, Q(np.int64(17), np.int64(283))))
    conflict = case((y, [.4116, .4116, .5884], Q(np.int64(1), np.int64(10000))))
    return dict(noiseless_one=fault, noisy_zero=zero,
                automatic_lost_endpoints=actual, automatic_false_conflict=conflict)


if __name__ == "__main__":
    report = run()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path = HERE / "blocker.json"
    if sys.argv[1:] == ["--record"]:
        path.write_text(text, encoding="utf8", newline="\n")
    elif sys.argv[1:] == ["--enforce"]:
        for name, record in report.items():
            if name.startswith("automatic"):
                assert record["certificate"]["status"] != "conflict", name
                if name.endswith("endpoints"):
                    assert record["accepted"] == [-.5, .5], name
                else:
                    assert record["accepted"][0] == -.5, name
            else:
                assert record["accepted"] == "unproved cut", name
    else:
        assert path.read_text(encoding="utf8") == text, "pinned run changed"
    for name, item in report.items():
        print(name, item["certificate"]["status"], item["accepted"], item["normalized_replay"])
