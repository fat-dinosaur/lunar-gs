"""Post hoc descriptions of the frozen independent scene flags. No new votes or p-values."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import prepare, check, plain


def patterns(own):
    subset = {r["case"] for r in own["scenes"] if r["family"] != "smooth" and r["regime"] != "nominal"}
    check(len(subset) == 384, "population")
    phase = {r["case"] for r in own["weights"]
             if r["method"] == "full" and r["w7"] > 0 and r["case"] in subset}
    hits = {}
    for m in METHODS:
        group = [r for r in own["scenes"] if r["case"] in subset and r["method"] == m]
        hits[m] = {k: {r["case"] for r in group if r[k]} for k in ("useful", "central", "shape", "lossy")}
    rows = []
    ref = hits["full"]
    for m, events in hits.items():
        for k in ref:
            a, b = ref[k], events[k]
            rows.append(dict(method=m, event=k, full_only=len(a-b), other_only=len(b-a),
                             both=len(a & b), neither=len(subset-(a | b)),
                             full_only_phase=len((a-b) & phase), other_only_phase=len((b-a) & phase)))
    by_type = []
    for f in ("crater", "rim", "rough"):
        for r in ("middle", "stress"):
            cases = {x["case"] for x in own["scenes"] if x["family"] == f and x["regime"] == r}
            check(len(cases) == 64, "stratum")
            by_type.append(dict(family=f, regime=r, n=len(cases), phase=len(phase & cases),
                                **{k: len(cases & v) for k, v in ref.items()},
                                joint=len(cases & ref["central"] & ref["shape"]),
                                central_lossy=len(cases & ref["central"] & ref["lossy"]),
                                shape_lossy=len(cases & ref["shape"] & ref["lossy"])))
    return rows, by_type


if __name__ == "__main__":
    check(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "--save"), "overlap.py TAG [--save]")
    folder, _ = prepare(sys.argv[1])
    from batch import sha, table, canonical, emit
    from measure import METHODS
    own = json.loads(plain(folder/"r115_independent.json").read_bytes())[0]
    seal = json.loads((HERE/"result.json").read_bytes())["diagnostics"]["independent_sha256"]
    check(sha(canonical(own)) == seal, "sealed scores")
    across, types = patterns(own)
    emit(HERE/"overlap.csv", table(across), len(sys.argv) == 3)
    emit(HERE/"strata.csv", table(types), len(sys.argv) == 3)
