"""E022 只从逐对证据汇总，无读写、手动覆盖或单臂准入入口。"""
from . import seals as s


def tally(cases):
    """Use all rows, including every rejected case, exactly once."""
    n = len(cases)
    q = sum(r["qualified"] for r in cases)
    q10 = sum(r["qualified10"] for r in cases)
    return dict(n=n, qualified=q, qualified10=q10, extension_losses=q-q10,
                dangerous=sum(r["dangerous"] for r in cases),
                rejected=sum(r["status"] != "ok" for r in cases))


def decision(split, pairs):
    s.require(tuple((p["group"], p["key"]) for p in pairs) == s.order(split),
              "wrong paired order or denominator")
    groups = {g: [p for p in pairs if p["group"] == g] for g in s.GROUPS[split]}
    formal = split == "test"
    danger = sum(p["old_dangerous"] or p["new_dangerous"] for p in pairs)
    identities = dict(both_chosen=sum(p["both_chosen"] for p in pairs),
                      chosen_equal=sum(p["chosen_equal"] for p in pairs),
                      status_equal=sum(p["status_equal"] for p in pairs),
                      sparse_equal=sum(p["sparse_equal"] for p in pairs))
    identity_ok = all(p["both_chosen"] and p["chosen_equal"] and p["status_equal"]
                      for p in pairs)
    counts = {}
    for domain, field in (("common6", "qualified"), ("common", "qualified10")):
        delta = [p[domain+"_delta"] for p in pairs]
        by_group = {g: sum(p["new_"+field] for p in batch) for g, batch in groups.items()}
        strict = sum(d > 0 for d in delta)
        decrease = sum(d < 0 for d in delta)
        pairing = identity_ok and danger == 0 and strict >= 9 and decrease == 0
        counts[domain] = dict(strict=strict, equal=delta.count(0), decreased=decrease,
                              new_by_group=by_group, new_total=sum(by_group.values()),
                              paired_pass=pairing if formal else None,
                              quota_pass=(min(by_group.values()) >= 4 and sum(by_group.values()) >= 9)
                              if formal else None)
    six, ten = counts["common6"], counts["common"]
    proceed = six["paired_pass"] and six["quota_pass"]
    extension = proceed and ten["paired_pass"] and ten["quota_pass"]
    return dict(schema=s.SCHEMA, split=split, diagnostic=not formal, n=len(pairs), primary="common6",
                qualified=six["new_total"], qualified10=ten["new_total"],
                extension_losses=six["new_total"]-ten["new_total"],
                dangerous=danger, identities=identities, domains=counts,
                paired_pass=six["paired_pass"], paired_pass10=ten["paired_pass"],
                proceed=proceed, extension_pass=extension)
