"""In-memory, fixed-domain disparity audit. No file readers, images, GPU or training code."""
from __future__ import annotations

from numbers import Real
import numpy as np


FB_T11 = 2073.606492738691 * 0.30156027102057065
# (row step, column step, radius in steps). Equal weight per eligible contrast.
STENCILS = {"x4": (0, 1, 4), "y4": (1, 0, 4), "x1": (0, 1, 1),
            "y1": (1, 0, 1), "diag1": (1, 1, 1), "anti1": (1, -1, 1)}
ARMS = ("field", "zer", "depth", "zero", "ablation")
EPS_MM = 1.e-8  # numeric deadband for diagnostic comparisons only


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def scalar(value, name):
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value), name)
    return float(value)


def array(a, shape, name, boolean=False):
    require(type(a) is np.ndarray and a.shape == shape, name + ": shape or type")
    if boolean:
        require(a.dtype == bool, name + ": boolean mask required")
        return a
    require(a.dtype.kind in "iuf" and a.dtype.itemsize <= 8, name + ": real numeric array required")
    return a.astype(np.float64, copy=False)


def count(mask):
    return int(np.count_nonzero(mask))


def mean(x, factor=1.):
    if not x.size:
        return None
    with np.errstate(over="raise", invalid="raise"):
        out = float(np.mean(x, dtype=np.float64))*factor
    require(np.isfinite(out), "nonrepresentable statistic")
    return out


def depth(d, fb):
    out = np.full(d.shape, np.nan)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        np.divide(fb, d, out=out, where=np.isfinite(d) & (d > 0))
    out[~np.isfinite(out) | (out <= 0)] = np.nan
    return out


def summary(e):
    """Absolute error in metres, NaN means unanswered. Every entry is in the denominator."""
    ok = np.isfinite(e)
    v = e[ok]
    n, missing = int(e.size), int(e.size-v.size)
    bad = count(v > 1.)
    cap = np.where(ok, np.minimum(e, 1.), 1.)
    raw = mean(v, 1000.)
    return dict(n=n, answered=n-missing, missing=missing, gt1_answered=bad, fail=bad+missing,
                fail_rate=(bad+missing)/n if n else None, capped_mm=mean(cap, 1000.),
                conditional_mae_mm=raw, complete_mae_mm=raw if not missing else None)


def edge4(z, ref, mask):
    """E073 uses endpoints only. No row wrap and no prediction-dependent pruning."""
    both = mask[:, :-4] & mask[:, 4:]
    def diff(v):
        return v[:, 4:][both]-v[:, :-4][both]
    return summary(np.abs(diff(z)-diff(ref)))


def indices(mask, spec):
    """Triples of flat indices. Require the whole straight reference segment in support."""
    dy, dx, radius = spec
    h, w = mask.shape
    r, c = abs(dy)*radius, abs(dx)*radius
    if h <= 2*r or w <= 2*c:
        return (np.empty(0, dtype=np.intp),)*3
    support = np.ones((h-2*r, w-2*c), bool)
    for step in range(-radius, radius+1):
        support &= mask[r+step*dy:h-r+step*dy, c+step*dx:w-c+step*dx]
    y, x = np.nonzero(support)
    middle = (y+r)*w+(x+c)
    off = (dy*w+dx)*radius
    return middle-off, middle, middle+off


def contrast(z, ix):
    l, c, r = ix
    v = z.ravel()
    return v[c]-(.5*v[l]+.5*v[r])


def capped(x, target):
    return np.where(np.isfinite(x), np.minimum(1., abs(x-target)), 1.)


def lower_gain(candidate, control, target, radius):
    """Minimum of loss(control)-loss(candidate) over each closed scalar interval."""
    lo, hi = target-radius, target+radius

    def gain(t):
        return capped(control, t)-capped(candidate, t)

    best = np.minimum(gain(lo), gain(hi))
    for arr in (candidate, control):
        for dx in (-1., 0., 1.):
            knot = np.where(np.isfinite(arr), arr+dx, lo)
            best = np.minimum(best, gain(np.clip(knot, lo, hi)))
    return best


def detail_pair(candidate, control, target, bound_m):
    a, b = capped(candidate, target), capped(control, target)
    gain = mean(b-a, 1000.)
    valid = np.isfinite(candidate)
    other_ok = np.isfinite(control)
    shared = valid & other_ok
    added, lost = valid & ~other_ok, ~valid & other_ok
    # Charge zero improvement to unmatched responses in this *additional* attribution diagnostic.
    paired = np.where(shared, b-a, 0.)
    result = dict(n=int(target.size), answered=count(valid), missing=count(~valid),
                  both_answered=count(shared), newly_answered=count(added), lost=count(lost),
                  both_missing=count(~valid & ~other_ok), paired_gain_mm=mean(paired, 1000.),
                  added_gain_mm=mean(np.where(added, b-a, 0.), 1000.),
                  lost_gain_mm=mean(np.where(lost, b-a, 0.), 1000.),
                  paired_lower_mm=None,
                  capped_mm=mean(a, 1000.), control_mm=mean(b, 1000.), gain_mm=gain,
                  ref_abs_mm=mean(abs(target), 1000.),
                  pred_abs_answered_mm=mean(abs(candidate[valid]), 1000.),
                  lower_gain_mm=None, sign_resolved=None, sign_kept=None)
    # Keep amplitude diagnostics separate from the primary loss; no favorable complete cases.
    result.update(signed_scale=None, residual_rms_mm=None, ref_rms_mm=None)
    if target.size:
        energy = float(np.mean(target*target))
        result["ref_rms_mm"] = float(1000*np.sqrt(energy))
        if valid.all() and energy > 0.:
            scale = float(np.mean(candidate*target) / energy)
            residual = candidate-scale*target
            result.update(signed_scale=scale, residual_rms_mm=float(1000*np.sqrt(np.mean(residual**2))))
    if bound_m is not None:
        rad = 2.*bound_m
        certain = abs(target) > rad
        same = np.sign(candidate) == np.sign(target)
        lower = lower_gain(candidate, control, target, rad)
        result.update(lower_gain_mm=mean(lower, 1000.),
                      paired_lower_mm=mean(np.where(shared, lower, 0.), 1000.),
                      sign_resolved=count(certain), sign_kept=count(certain & valid & same))
    return result


class Panel:
    """Define all evaluator-only inputs once. Arrays are caller supplied, never inferred from names."""
    def __init__(self, *, roi, q, terrain, ref_z_m, ref_d_px, old_d_px, fb_px_m,
                 pooled_e073=True, bound_m=None):
        require(type(roi) is np.ndarray and roi.ndim == 2 and min(roi.shape) > 0, "roi dimensions")
        require(type(pooled_e073) is bool, "pooled_e073")
        shape = self.shape = roi.shape
        self.fb = scalar(fb_px_m, "fb_px_m")
        require(self.fb > 0, "fB must be positive in px m")
        self.bound = None if bound_m is None else scalar(bound_m, "bound_m")
        require(self.bound is None or 0. <= self.bound <= np.finfo(float).max/4, "bound_m range")
        use = array(roi, shape, "roi", True) & array(q, shape, "q", True)
        tt = use & array(terrain, shape, "terrain", True)
        self.z = np.where(use, array(ref_z_m, shape, "ref_z_m"), np.nan)
        self.d = np.where(use, array(ref_d_px, shape, "ref_d_px"), np.nan)
        require((np.isfinite(self.z[use]) & (self.z[use] > 0) & np.isfinite(self.d[use])
                 & (self.d[use] > 0)).all(), "invalid reference on Q and ROI")
        expected_d = depth(self.z[use], self.fb)
        require(np.allclose(self.d[use], expected_d, rtol=0., atol=1e-9), "reference fB/Z mismatch")
        old = array(old_d_px, shape, "old_d_px")
        base = depth(old, self.fb)
        s = np.isfinite(old) & (old > 0)
        require(np.array_equal(s[use], np.isfinite(base[use])), "nonrepresentable original depth")
        main = tt & s
        self.old_z = base
        self.old_error = abs(base-self.z)
        fine = main & (self.old_error <= 1.) & (abs(old-self.d) <= 1.)
        coarse = main & (self.old_error > 1.)
        self.masks = dict(main=main, fine=fine, middle=main & ~fine & ~coarse, coarse=coarse,
                          tt=tt, outside=tt & ~s, q=use, q_s=use & s)
        if pooled_e073:
            require(shape == (385, 1281) and abs(self.fb-FB_T11) <= 1e-12, "T11 shape or fB")
            require((count(main), count(fine), count(fine[:, :-4] & fine[:, 4:]))
                    == (75660, 50703, 47778), "E073 denominators")
        self.pooled = pooled_e073

    def read(self, d_px, alpha=None, half=False):
        require(type(half) is bool and (not half or alpha is not None), "half needs explicit alpha")
        d = array(d_px, self.shape, "d_px")
        z = depth(d, self.fb)
        if alpha is not None:
            a = array(alpha, self.shape, "alpha")
            ok = np.isfinite(a) & (a > 0.) & (a <= 1.)
            if half:
                ok &= a >= .5
            z[~ok] = np.nan
        return d, z

    def _points(self, d, z, key):
        m = self.masks[key]
        dz = z[m]-self.z[m]
        ok = np.isfinite(dz)
        e = abs(dz)
        px = abs(d[m][ok]-self.d[m][ok])
        row = summary(e)
        hits = count((px <= 1.) & (e[ok] <= 1.))
        row.update(bias_mm=mean(dz[ok], 1000.), conditional_mae_px=mean(px),
                   le1px=count(px <= 1.), gt1_le4px=count((px > 1.) & (px <= 4.)),
                   gt4px=count(px > 4.), near_gt1m=count(dz < -1.), far_gt1m=count(dz > 1.),
                   fine_hits=hits, fine_lost_or_missed=int(e.size)-hits)
        if key in ("main", "fine", "middle", "coarse"):
            prior = self.old_error[m]
            row.update(better=count(e < prior), equal=count(e == prior), worse=count(e > prior),
                       worse_or_missing=count(~ok | (e > prior)),
                       recovered_to_1m=count((prior > 1.) & (e <= 1.)),
                       newly_bad_or_missing=count((prior <= 1.) & (~ok | (e > 1.))))
            if key == "fine":
                row["mean_protected"] = bool(ok.all() and mean(e) <= mean(prior)) if e.size else None
        return row

    def detail(self, z, control=None):
        """Internal Z arrays must encode invalids as NaN. No reference-selected feature peaks."""
        rows = {}
        totals = dict(n=0, answered=0, missing=0, both_answered=0, newly_answered=0, lost=0,
                      both_missing=0)
        sums = dict(capped_mm=0., control_mm=0., gain_mm=0., lower_gain_mm=0.,
                    paired_gain_mm=0., paired_lower_mm=0., added_gain_mm=0., lost_gain_mm=0.)
        touched = np.zeros(self.shape, bool)
        for name, spec in STENCILS.items():
            ix = indices(self.masks["tt"], spec)
            for tap in ix:
                touched.ravel()[tap] = True
            ref = contrast(self.z, ix)
            a = contrast(z, ix)
            b = np.zeros_like(ref) if control is None else contrast(control, ix)
            row = rows[name] = detail_pair(a, b, ref, self.bound)
            for k in totals:
                totals[k] += row[k]
            for k in sums:
                if row[k] is not None:
                    sums[k] += row[k]*row["n"]
        n = totals["n"]
        totals.update({k: val/n if n else None for k, val in sums.items()})
        if self.bound is None:
            totals["lower_gain_mm"] = totals["paired_lower_mm"] = None
        totals["untouched_tt"] = count(self.masks["tt"] & ~touched)
        rows["pooled"] = totals
        return rows

    def score(self, d_px, *, alpha=None, half=False):
        d, z = self.read(d_px, alpha, half)
        with np.errstate(invalid="ignore", over="raise"):
            ans = {k: self._points(d, z, k) for k in self.masks}
            ans["x4"] = {k: edge4(z, self.z, self.masks[k]) for k in ("main", "fine", "tt", "outside")}
            ans["detail_vs_flat"] = self.detail(z)
        ans["old_x4f"] = edge4(self.old_z, self.z, self.masks["fine"])
        ans.update(pooled_e073=self.pooled, bound_m=self.bound,
                   support="half" if half else "positive" if alpha is not None else "disparity")
        return ans


def score(d_px, *, alpha=None, half=False, **inputs):
    """One exported disparity map. See Panel for mandatory, explicit keyword inputs."""
    return Panel(**inputs).score(d_px, alpha=alpha, half=half)


def replay(*, candidates_px, eligible, fallback_px, selected, outputs):
    """Reference-free label check. Shape K,H,W. Index -1 = prescribed fallback, not abstention."""
    require(set(outputs) == set(ARMS) and set(selected) == set(ARMS)-{"zer"}, "arm set")
    require(type(candidates_px) is np.ndarray and candidates_px.ndim == 3
            and min(candidates_px.shape) > 0, "candidates K,H,W")
    k, h, w = candidates_px.shape
    bank = candidates_px
    require(bank.dtype.kind == "f" and bank.dtype.itemsize <= 8, "floating candidate bank")
    allowed = array(eligible, bank.shape, "eligible", True)
    base = array(fallback_px, (h, w), "fallback")
    for plane, valid in zip(bank, allowed):
        require(not np.any(valid & (~np.isfinite(plane) | (plane <= 0))), "invalid candidate")
    require(not np.any(~np.isnan(base) & (~np.isfinite(base) | (base <= 0))), "use NaN for missing fallback")
    zer = array(outputs["zer"], base.shape, "zer")
    require(np.array_equal(zer, base, equal_nan=True), "different fallback")
    result = {}
    for key in ("field", *ARMS[2:]):
        idx = selected[key]
        require(type(idx) is np.ndarray and idx.shape == (h, w) and idx.dtype.kind == "i"
                and ((idx >= -1) & (idx < k)).all(), "index or shape")
        y, x = np.nonzero(idx >= 0)
        gather = idx[y, x], y, x
        require(allowed[gather].all(), "ineligible choice")
        expected = base.copy()
        expected[y, x] = bank[gather]
        actual = array(outputs[key], base.shape, key)
        require(np.array_equal(expected, actual, equal_nan=True), "off-bank export: "+key)
        changed = (actual != base) & ~(np.isnan(actual) & np.isnan(base))
        result[key] = dict(n=h*w, chosen=len(y), fallback=count(idx == -1),
                           changed=count(changed), missed=count(~np.isfinite(actual)))
    ai = selected["field"]
    for key in ARMS[2:]:
        bi = selected[key]
        both = (ai >= 0) & (bi >= 0)
        result[key]["versus_field"] = dict(both_candidates=count(both),
            different_index=count(both & (ai != bi)),
            different_value=count(both & (outputs["field"] != outputs[key])),
            field_only_fallback=count((ai < 0) & (bi >= 0)),
            control_only_fallback=count((ai >= 0) & (bi < 0)), both_fallback=count((ai < 0) & (bi < 0)))
    return result


def point_margin(chosen, other, ref, mask, bound_m):
    """Separate sensitivity check, not a claim about unobserved support or failure counts."""
    out = dict(capped_lower_mm=None, complete_lower_mm=None)
    if bound_m is None or not mask.any():
        return out
    a, b, t = chosen[mask], other[mask], ref[mask]
    out["capped_lower_mm"] = mean(lower_gain(a, b, t, bound_m), 1000.)
    if (np.isfinite(a) & np.isfinite(b)).all():
        # The difference of two uncapped absolute losses is monotone in the reference.
        lo, hi = t-bound_m, t+bound_m
        out["complete_lower_mm"] = mean(np.minimum(abs(b-lo)-abs(a-lo),
                                                   abs(b-hi)-abs(a-hi)), 1000.)
    return out


def compare(panel, outputs):
    """Proposed development screen on already sealed valid disparities (NaN where unanswered).

    No authentication, image access or support inference. Replay and provenance checks are separate.
    """
    require(set(outputs) == set(ARMS), "expected field, zer, depth, zero and ablation")
    measured = {name: panel.score(outputs[name]) for name in ARMS}
    field = measured["field"]
    _, chosen = panel.read(outputs["field"])
    tt = panel.masks["tt"]
    gates, transitions, margins = {}, {}, {}
    detail = {"flat": field["detail_vs_flat"]}
    if not field["main"]["n"] or not field["fine"]["n"] or not field["x4"]["fine"]["n"]:
        gates["support"] = False
    gates["main_complete"] = field["main"]["complete_mae_mm"] is not None
    for name in ARMS[1:]:
        row = measured[name]
        _, other = panel.read(outputs[name])
        detail[name] = panel.detail(chosen, other)
        margins[name] = {k: point_margin(chosen, other, panel.z, panel.masks[k], panel.bound)
                         for k in ("main", "tt", "fine")}
        add = tt & ~np.isfinite(other) & np.isfinite(chosen)
        lost = tt & np.isfinite(other) & ~np.isfinite(chosen)
        errors = abs(chosen[add]-panel.z[add])
        same = tt & np.isfinite(other) & np.isfinite(chosen)
        ea, eb = abs(chosen[same]-panel.z[same]), abs(other[same]-panel.z[same])
        da = abs(outputs["field"][same].astype(float)-panel.d[same])
        db = abs(outputs[name][same].astype(float)-panel.d[same])
        good_a, good_b = (ea <= 1.) & (da <= 1.), (eb <= 1.) & (db <= 1.)
        transitions[name] = dict(both_answered=count(same), gained_fine=count(good_a & ~good_b),
                                 lost_fine=count(~good_a & good_b), closer=count(ea < eb),
                                 farther=count(ea > eb), equal=count(ea == eb),
                                 fixed_gt1m=count((ea <= 1.) & (eb > 1.)),
                                 introduced_gt1m=count((ea > 1.) & (eb <= 1.)),
                                 newly_answered=count(add), lost=count(lost),
                                 new_gt1m=count(errors > 1.), new_mae_mm=mean(errors, 1000.),
                                 max_new_mm=float(errors.max()*1000) if errors.size else None)
        gates[name+"/new_holes"] = not np.any(lost)
        gates[name+"/unsafe_fill"] = not np.any(errors > 1.)
        for group in ("tt", "main", "fine", "x4f"):
            a, b = ((field["x4"]["fine"], row["x4"]["fine"]) if group == "x4f"
                    else (field[group], row[group]))
            gates[name+"/"+group] = bool(
                a["n"] and a["fail"] <= b["fail"]
                and a["capped_mm"] <= b["capped_mm"] + EPS_MM)
        gates[name+"/kept"] = field["fine"]["fine_hits"] >= row["fine"]["fine_hits"]
        ma, mb = (v["main"]["complete_mae_mm"] for v in (field, row))
        gates[name+"/full"] = ma is not None and (mb is None or ma <= mb + EPS_MM)
        ta, tb = (v["tt"]["complete_mae_mm"] for v in (field, row))
        gates[name+"/full_tt"] = tb is None or (ta is not None and ta <= tb + EPS_MM)
    for name, report in detail.items():
        r = report["pooled"]
        gates[name+"/contrast"] = r["gain_mm"] is not None and r["gain_mm"] > EPS_MM
        gates[name+"/paired"] = r["paired_gain_mm"] is not None and r["paired_gain_mm"] > EPS_MM
    failed = [k for k, passed in gates.items() if not passed]
    weak = None if panel.bound is None else [
        name for name, items in detail.items() if any(
            items["pooled"][k] is None or items["pooled"][k] <= EPS_MM
            for k in ("lower_gain_mm", "paired_lower_mm"))]
    state = ("fail" if failed else "nominal_only" if weak is None else
             "noise_unresolved" if weak else "conditional_gain")
    # Legacy SGBM selects the historical fine subset. It is not the frozen zer arm.
    old = field["old_x4f"]["complete_mae_mm"]
    now = field["x4"]["fine"]["complete_mae_mm"]
    preserve = dict(old_fine_mean=field["fine"]["mean_protected"],
                    old_x4f=bool(old is not None and now is not None and now <= old + EPS_MM),
                    old_fine_all=bool(field["fine"]["n"] and not field["fine"]["fine_lost_or_missed"]))
    risks = [k+"/"+sub+"/"+metric for k, checks in margins.items() for sub, pair in checks.items()
             for metric, delta in pair.items() if delta is not None and delta < -EPS_MM]
    joint = state
    if state == "conditional_gain":
        if not all(preserve.values()):
            joint = "legacy_not_preserved"
        elif risks:
            joint = "point_risk"
    return dict(screen=joint, selection_screen=state, preservation=preserve,
                failed=failed, unresolved=weak, scores=measured, paired_detail=detail,
                transitions_tt=transitions, point_margins=margins, point_risks=risks)
