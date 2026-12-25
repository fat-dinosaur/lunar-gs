"""Predefined contrast rules. None receives the true match."""
from archive import gate
from evidence import (MASK, admissible, certify, flag, freeze, line_mask,
                      near, span)


def gated(peaks, width=0.075):
    return peaks[0] if gate(peaks, width) == "ok" else None


def evaluate(record, estimates):
    s = freeze(record)
    nominal = record["nominal"]
    local = estimates["Bjoint"]["solution"]
    dense = estimates["I4"]["solution"]
    mask = line_mask(s, nominal, dense)
    bj_mask = line_mask(s, nominal, local)
    kept = [p for j, p in enumerate(s[3]) if bj_mask & flag(3, j)]
    anchor = s[4][0] if s[4] else None
    r1, r2 = certify(s, 1), certify(s, 2)
    only_absolute = certify(s, 2, relative=0.)
    agree = bool(anchor is not None and admissible(anchor) and (mask & flag(4)) and
                 r2.witnesses & mask)
    dense_ok = bool(anchor is not None and admissible(anchor) and (mask & flag(4))
                    and len(s[4]) >= 2)
    dense_gap = (anchor[2]-s[4][1][2]) if dense_ok else 0.
    dense_cut = (0.005+0.10*max(0., 1.-anchor[2])) if dense_ok else 1.
    decisions = {
        "Bjoint": gated(s[3]), "I4": gated(s[4]), "I4_010": gated(s[4], 0.010),
        "I4_005": gated(s[4], 0.005),
        "legacy": gated(kept), "two_left": gated(kept) if len(kept) >= 2 else None,
        "veto": gated(s[3]) if bj_mask & flag(3) else None,
        "adaptive_dense": anchor if dense_ok and dense_gap > dense_cut else None,
        "agreement": anchor if agree else None, "union": r1.decide(mask),
        "no_relative": only_absolute.decide(mask), "no_vote": r2.decide(MASK),
        "protected": r2.decide(mask),
    }
    reason = r2.reason
    if r2.decide() and decisions["protected"] is None:
        reason = "veto"
    return dict(outputs=decisions, status=reason, boxes=r2.boxes, mask=mask,
                radius=span(r2.boxes, anchor) if decisions["protected"] else None)
