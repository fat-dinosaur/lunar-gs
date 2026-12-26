"""In-memory E020 rehearsal. No access to custody or actual reference files."""
from collections import Counter
from .population import SIZES, observations, require
from .score import score


def rehearse(rows):
    _, eligible, order, _ = observations(rows)
    out = {}
    for mode in ("empty", "all"):
        count = Counter()
        records = []
        for w, k in order:
            ok = eligible[k] and mode == "all"
            records.append(dict(window=w, local_id=k, relative_mm=count[w]*100 if ok else None,
                                reason="" if ok else "radius_missing" if eligible[k] else "prediction_missing"))
            if ok:
                count[w] += 1
        trials, summary, strata = score(rows, records, False)
        require(len(trials) == 13827 and len(strata) == 1352, "rehearsal denominator")
        out[mode] = {}
        for key, group in summary["groups"].items():
            check = out[mode][key] = {}
            for d in SIZES:
                info = group[d]
                n = info["available"]
                require(n == (info["predicted"] if mode == "all" else 0), "synthetic availability")
                if not n:
                    require(all(v["mae_m"] is None and v["service5"] == 5.
                                for v in info["methods"].values()), "empty service")
                check[d] = dict(n=n, coverage=info["coverage"])
    return out
