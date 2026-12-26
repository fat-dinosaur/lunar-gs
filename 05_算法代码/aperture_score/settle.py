"""E020 loss-versus-credit cross-check, applied to E022 authorized relative records."""
from collections import Counter

import eimmart_score as base
from eimmart_score.population import require
from .inputs import eligibility, metadata, normalize


def _score(rows, records, extension, eligible, reasons):
    # The edge-level diagnostics returned by the old engine stay local.
    trials, summary, strata = base.score(rows, records, extension)
    require(len(trials) == 13827 and len(strata) == 1352, "wrong reporting population")
    del trials
    summary.update(metadata(rows, eligible))
    summary["reference_reasons"] = reasons
    summary["scope"] = "ten" if extension else "six"
    summary["conclusions"] = dict(
        primary=summary["primary"]["passes"], primary_reverse=summary["primary"]["reverse_passes"],
        secondary=summary["secondary"]["all_pass"] if extension else None,
        traditional=summary["traditional"]["all_pass"] if extension else None)
    return summary, strata


def score(rows, records, extension):
    eligible = eligibility(rows)
    clean, _, why = normalize(rows, records)
    return _score(rows, clean, extension, eligible, why)


def _channel(rows, records):
    c = base.channel_summary(rows, records)
    c["schema"] = "E022.aperture_channel.1"
    return c


def channel_summary(rows, records):
    eligibility(rows)
    return _channel(rows, normalize(rows, records)[0])


def substitute(eligible, order, mode):
    """Artificial values in permitted slots only, with the canonical per-window origin."""
    require(mode in ("empty", "all"), "unexpected rehearsal")
    count = Counter()
    out = []
    for w, key in order:
        ok = mode == "all" and eligible[key]
        out.append(dict(window=w, local_id=key, relative_mm=100*count[w] if ok else None,
                        reason="" if ok else "radius_missing" if eligible[key] else "prediction_missing"))
        count[w] += int(ok)
    return out
