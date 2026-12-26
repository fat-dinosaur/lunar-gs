"""E020 pre-contract receipt checks: synthetic memory sources only."""
from collections import Counter

from frozen import IDS, METHODS, SCHEMA, VIEWS, encode, require, sha


def inspect_fixture(modules, src, job_pin, prediction_pin):
    """No path parameter. Build the station binding separately from the receipts."""
    require(type(src) is modules.synthetic.Fixture, "artificial memory fixture required")
    require(1 <= len(src.stations) <= 13, "only small artificial ledgers")
    stations = modules.horizontal.reconstruct(*modules.synthetic.toy_geometry(len(src.stations)))
    raw = src.public("prediction.json")
    obj, audit = modules.identity.manifest(raw,prediction_pin,job_pin,stations)
    require(obj["schema"]==SCHEMA and audit["revision"]=="R056.synthetic-only"
            and audit["environment"]["system"]=="toy","not a synthetic declaration")
    require(obj["job"]==modules.synthetic.job(),"unknown synthetic job")
    require(set(src.local_data)==set(IDS[:len(stations)]) and
            set(src.public_data)=={"prediction.json",*(k+".json" for k in src.local_data)},
            "unlisted station, missing or extra artifact")
    ledger = modules.support.Ledger()
    totals,phases,seen = Counter(),Counter(),{}
    defects,identities = [],[]
    for st,rec in zip(stations,obj["records"],strict=True):
        key = st["position"]["key"]
        require(set(src.local_data[key])==set(modules.witness.PARTS),"station file inventory")
        try:
            row,flags = modules.witness.station_check(src,st,rec,job_pin,seen)
        except Exception as exc:
            raise ValueError("fixture "+key+" rejected: "+str(exc)) from exc
        ledger.add(st,flags,mapped=row["phase"]=="mapped")
        totals.update({k:row[k] for k in ("frames","spots","same","cross","valid_nodes",
                                          "total_nodes","array_count")})
        phases[row["phase"]] += 1
        defects.append(row["max_pressure_error_m"])
        identities.append(modules.identity.expected_binding(st["position"],job_pin))
    require(totals["spots"]*289==totals["total_nodes"],"pressure population")
    support = ledger.finish()
    return dict(schema=SCHEMA,study="E020",synthetic_only=True,official_review=False,
                contract_pending=True,pids=VIEWS,methods=METHODS,n=len(stations),
                binding_digest=sha(encode(identities)),phases=dict(phases),totals=dict(totals),
                max_pressure_error_m=max(defects),full_weight_exact={
                    k:support["overall"]["common"][k+"_mass_exact"] for k in ("same","cross")},
                all_weight_exact={
                    k:support["overall"]["all"][k+"_mass_exact"] for k in ("same","cross")})
