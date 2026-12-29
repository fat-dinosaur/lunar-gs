"""Post-hoc limitations of raw-lamp protection on disclosed T11 only."""
import numpy as np

from source import SITES, require


def hard_limits(w, out):
    a = w.a
    old = a["M"]
    dp = a["DP"]
    h = a["H"]
    expanded = a["DPH"]
    single = a["mult"] == 1
    require(np.array_equal(expanded, np.minimum(dp, h)), "expansion")
    # All choices below are conditional on the reference. In the first test,
    # choose DP by default. Use H only to eliminate the missing mass of bad
    # addresses. The support is unchanged.
    minimal = dp.copy()
    for site in SITES:
        j, _, limit, cap, _ = w.limits[site]
        floor = int((np.minimum(dp[j], old[j]) > 1).sum())
        needed = max(0, floor-limit)
        ix = np.flatnonzero(j & single & (dp > 1) & (h <= 1))
        require(needed <= len(ix), "too few singleton recoveries")
        minimal[ix[:needed]] = h[ix[:needed]]
        for count in (1, 2):
            u = j & (a["mult"] == count)
            out["source_gain"].append(dict(
                site=site, starts=count, n=int(u.sum()),
                D_bad=int((a["D"][u] > 1).sum()), DP_bad=int((dp[u] > 1).sum()),
                DPM_bad=int((np.minimum(dp[u], old[u]) > 1).sum()),
                DPH_bad=int((expanded[u] > 1).sum()),
                H_rescues_DP=int((u & (dp > 1) & (h <= 1)).sum()),
                H_used_witness=int((u & (minimal < dp)).sum())))
        # Sufficient certificate: every original fine term is protected vs PC.
        require((minimal[j] > 1).sum() <= limit and
                1000*minimal[j].mean() < 1000*cap/(1 << 54)/int(j.sum())-1e-6,
                "station controls")
    require(np.all(minimal <= dp) and 10*a["mult"][minimal > 1].sum() <= 3*w.old, "H minimum")

    def violates(x, prefix):
        return ((a["f0"] & (x > a[prefix+"0"])) | (a["f1"] & (x > a[prefix+"1"])))

    d_bad, p_bad = violates(old, "D"), violates(old, "P")
    for label, must in (("D", d_bad), ("PC", p_bad), ("D+PC", d_bad | p_bad)):
        repaired = np.where(must, np.minimum(old, expanded), old)
        if label != "D":
            require(not violates(repaired, "P").any(), "per-start PC")
        if label != "PC":
            require(not violates(repaired, "D").any(), "per-start D")
        require(np.array_equal(must, repaired < old), "hard editing floor")
        for group in ("pool", *SITES):
            j, _, cap, cap_sum, _ = w.limits[group]
            extra = max(0, int((repaired[j] > 1).sum())-cap)
            fixes = np.flatnonzero(j & ~must & (repaired > 1) & (expanded <= 1))
            extra_ids = fixes[np.argsort(-(repaired-expanded)[fixes], kind="stable")[:extra]]
            result = repaired.copy()
            result[extra_ids] = expanded[extra_ids]
            cohort = (result[j] > 1).sum()
            mean = 1000*result[j].mean()
            mean_cap = 1000*cap_sum/(1 << 54)/int(j.sum())
            # Repeat gates only have an interpretation for the pool.
            per_pair = [1000*(result[g]-a["P"+str(t % 2)][g]).mean()
                        for t, g in enumerate(w.pair)] if group == "pool" else []
            out["hard"].append(dict(
                protection=label, scope=group, required=int(must[j].sum()),
                bad_after_required=int((repaired[j] > 1).sum()),
                extra_for_bad=extra, extra_tried=len(extra_ids),
                union_bad=int(cohort), union_mm=mean, union_cap=cap, union_cap_mm=mean_cap,
                rep_bad=int(a["mult"][result > 1].sum()) if per_pair else "",
                avg_delta_PC_mm=np.mean(per_pair) if per_pair else "",
                worst_delta_PC_mm=max(per_pair) if per_pair else "",
                union_ok=int(cohort <= cap and mean <= mean_cap)))
