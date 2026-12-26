"""Freeze-bound E020 horizontal roster, strictly artificial readings. No command arguments."""
from copy import deepcopy
import json
from types import FunctionType

from frozen import HERE, IDS, TRACKS, compare, encode, portable, require, sha
from layout import roster, table
from published import crosscheck, sources


def artificial(module,files,stations):
    """Reuse the synthetic constructor with a fresh copy of the checked public tables."""
    winners = set()
    for orbit in TRACKS:
        rows = [s for s in stations if s["position"]["orbit"]==orbit]
        winners.add(max(rows,key=lambda x:len(x["beams"]))["position"]["key"])
    statuses = ["ok" if k in winners else ("no_overlap" if i%2 else "plane_support")
                for i,k in enumerate(IDS)]
    def geometry(n):
        require(n==364,"artificial denominator")
        return tuple(table(files,key) for key in ("centers","spots","edges"))
    factory = module.Fixture.__init__
    build = FunctionType(factory.__code__,dict(factory.__globals__,toy_geometry=geometry))
    src = object.__new__(module.Fixture)
    build(src,statuses)
    require(json.loads(src.public("prediction.json"))["job"]==module.job(),"unknown fixture")
    return src,winners


def counterexample(m,c,pub,src,stations,records):
    """A digest-consistent but geometrically impossible bin passes the shape-only checks."""
    bad = deepcopy(records[0])
    edge = bad["same_edges"][0]
    edge["bin15"] = (edge["bin15"]+1)%12
    c.verify_receipt(bad,c.binding(stations[0]["position"],src.job))
    changed = encode(bad)
    src.public_data["001.json"] = src.local_data["001"]["receipt.json"] = changed
    altered = json.loads(src.public("prediction.json"))
    altered["records"][0]["receipt_sha256"] = sha(changed)
    raw = src.public_data["prediction.json"] = encode(altered)
    obj,_ = m.identity.manifest(raw,sha(raw),src.job,stations)
    for f,reason in [(lambda:pub.support(obj,[bad,*records[1:]]),"wrong comparison edges"),
                     (lambda:m.witness.station_check(src,stations[0],obj["records"][0],src.job,{}),
                      "bin15 exact")]:
        try:
            f()
        except ValueError as error:
            require(reason in str(error),"unexpected failure "+str(error))
        else:
            raise ValueError("undetected incorrect bin")
    return dict(artificial=True,receipt_local_checks="pass",
                public_table_comparison="reject",independent_geometry="reject")


def run(files,m):
    stations,horizontal = roster(files,m)
    require((HERE/"horizontal.json").read_bytes()==encode(horizontal),"changed roster")
    c,pub,report = crosscheck(files,stations)
    src,winners = artificial(m.synthetic,files,stations)
    require(set(src.local_data)==set(IDS) and set(src.public_data)==m.identity.NAMES and
            all(set(v)==set(m.witness.PARTS) for v in src.local_data.values()),"test population")
    # Old report metadata contain the original study name and dummy file digests.
    # Keep only checked numerical fields. Never export an artificial seal or a review.
    audit = m.witness.examine(src,stations,src.job,src.expected)
    manifest = json.loads(src.public("prediction.json"))
    records = [json.loads(src.public(k+".json")) for k in IDS]
    for st,r in zip(stations,records,strict=True):
        b = c.binding(st["position"],src.job)
        c.verify_receipt(r,b)
        require(c.encode(b)==encode(m.identity.expected_binding(st["position"],src.job)),
                "contract binding")
    reference = pub.support(manifest,records)
    support = audit["support"]
    require(reference["common_disc_reasons"]==support["common_disc_reasons"],"reasons")
    for orbit in ["all_tracks",*map(str,TRACKS)]:
        top = orbit=="all_tracks"
        a,b = [(k[orbit] if top else k["by_track"][orbit]) for k in (reference,support)]
        require(encode(a)==encode({k:b[k] for k in a}),"public aggregate "+orbit)
        for kind in ("same","cross"):
            require(b[kind+"_exact"]["full_ten"]==("1/28" if top else "1/364"),
                    "unexpected artificial weight")
    ok = [s for s in stations if s["position"]["key"] in winners]
    counts = audit["totals"]
    require(audit["n"]==364 and len(ok)==audit["phase_counts"]["mapped"]==13 and
            max(len(s["beams"]) for s in ok)==14 and
            counts==dict(frames=883,spots=3374,same=5648,cross=8179,total_nodes=975086,
                         array_count=364*4+13*40,valid_nodes=sum(len(s["beams"])*289 for s in ok))
            and audit["max_pressure_error_m"]<1.e-11,"artificial job counts or integration")
    return dict(**report,synthetic_only=True,official_review=False,assets_opened=False,
                positions_sha256=horizontal["positions_sha256"],clock_keys_sha256=horizontal["clock_keys_sha256"],
                phases=audit["phase_counts"],windows=364,totals=counts,valid_mass_exact_per_kind="1/28",
                max_pressure_error_m=audit["max_pressure_error_m"],public_aggregates_match=True,
                resealed_bin_error=counterexample(m,c,pub,src,stations,records))


if __name__=="__main__":
    files = sources()
    with portable(files) as m:
        report = run(files,m)
        compare("rehearsal.json",report)
        print("SYNTHETIC ONLY",report["totals"],report["max_pressure_error_m"])
