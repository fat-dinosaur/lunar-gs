"""Only the synthetic rehearsal, with an initialized per-window counter."""
from jackson_score.population import SIZES, observations
from jackson_score.score import score


def rehearse(rows):
    """Repeat the support of the sealed predictions, using no real reference."""
    beams,eligible,order,edges=observations(rows)
    out={}
    for mode in ("empty","all"):
        records=[]
        index={}
        for w,k in order:
            ok=eligible[k] and mode=="all"
            delta=index.setdefault(w,0)*100 if ok else None
            index[w]=index.get(w,0)+int(ok)
            reason="" if ok else ("radius_missing" if eligible[k] else "prediction_missing")
            records.append(dict(window=w,local_id=k,relative_mm=delta,reason=reason))
        trials,summary,strata=score(rows,records,False)
        if len(trials)!=10749 or len(strata)!=16*4*26:
            raise ValueError("denominator")
        check={}
        for key,x in summary["groups"].items():
            check[key]={}
            for d in SIZES:
                y=x[d]
                n=y["available"]
                if n!=(0 if mode=="empty" else y["predicted"]):
                    raise ValueError("synthetic reference availability")
                if not n:
                    for result in y["methods"].values():
                        if result["mae_m"] is not None or result["service5"]!=5.:
                            raise ValueError("empty scoring")
                check[key][d]=dict(n=n,coverage=y["coverage"])
        out[mode]=check
    return out
