"""R091 post-hoc diagnostics from public predictions and unsigned summaries only."""
from argparse import ArgumentParser
import csv
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evidence import ALT, CAPS, CONFIG, IMPLEMENTATION, METHODS, MODES, REV, T, check, data_for, encode, np, sha

EPS = 1e-9
P = METHODS.index("plane")


def expectation(w, x):
    return float(w @ x)


def trend(win, es, w, z):
    """Within-station orthogonal projection in original edge weights."""
    fit = np.zeros_like(z, dtype=float)
    zero = np.zeros(len(win), dtype=bool)
    thin = no_df = 0
    windows = np.unique(win)
    for station in windows:
        i = win == station
        root = np.sqrt(w[i, None])
        u, s, _ = np.linalg.svd(es[i]*root, full_matrices=False)
        r = int(np.count_nonzero(s > 1.e-12*s[0]))
        thin += int(r < 2)
        if r == i.sum():
            zero[i] = True
            no_df += 1
        basis = u[:, :r]
        fit[i] = (basis @ (basis.T @ (root*z[i])))/root
    check(np.max(np.abs((fit*w[:, None]).T @ (z-fit))) < EPS, "orthogonality")
    return fit, dict(windows=int(len(windows)), rank_lt2=thin, no_df=no_df,
                     no_df_fraction=float(w[zero].sum()/w.sum()))


def blend(delta, distance, alpha):
    return alpha*(delta-(1-alpha)*distance)


def parts(m, delta, low, high):
    # MSE change from T if only the trend or only the remainder were restored.
    d = low+high
    if d == 0:
        check(abs(delta) < EPS, "coincident predictors")
        return 0., 0., 0., 0.
    unused = m-(delta-d)**2/(4*d)
    check(unused >= -EPS, "Cauchy")
    span = 2*np.sqrt(max(0., unused)*low*high/d)
    a, b = delta*low/d, delta*high/d
    return a-span, a+span, b-span, b+span


def bounded_split(gain, a, b):
    """If A+B=gain and |A|<=a, |B|<=b then bound A."""
    low, high = max(-a, gain-b), min(a, gain+b)
    check(low <= high+EPS, "contrast exceeds capacity")
    return low, high


def win_bound(w, capacity, gain):
    """Optimistic divisible mass, conservative absolute tolerance on the target."""
    i = np.argsort(-capacity, kind="stable")
    target = max(0., abs(gain)-2*EPS)
    if not target:
        return 0.
    cum = np.cumsum((w*capacity)[i])
    j = int(np.searchsorted(cum, target))
    check(j < len(i) and capacity[i[j]] > 0, "insufficient capacity")
    return float(w[i[:j]].sum()+(target-(cum[j-1] if j else 0.))/capacity[i[j]])


def amp_control(q, j, t, p, mj, mt, mp):
    # Exploratory: choose the closest prediction to T, without loss information.
    a, b = j-p, t-p
    d = expectation(q, a*a)
    e = expectation(q, b*b)
    check(d > EPS and e > EPS, "no contrast to plane")
    ratio = expectation(q, a*b)/d
    remain = expectation(q, (b-ratio*a)**2)
    mb = mp+blend(mj-mp, d, ratio)
    check(mb >= 0 and (mb-mt-remain)**2 <= 4*mt*remain+EPS, "amplitude moment")
    return dict(scale=ratio, original_gap_m2=expectation(q, (j-t)**2), remaining_gap_m2=remain,
                delta_m2=mj-mt, j_minus_scaled_m2=mj-mb, scaled_minus_t_m2=mb-mt)


def risk(q, w, tr, tracks, d, low, high, scores, j):
    # Original contributions add; leave-one-out ratios re-normalize the remaining support.
    mass = np.array([w[tr == k].sum() for k in tracks])
    gap = np.array([expectation(w[tr == k], d[tr == k]**2) for k in tracks])
    p = mass.sum()
    mj, mt = scores[:, j].sum()/p, scores[:, T].sum()/p
    delta = mj-mt
    dist = expectation(q, d*d)
    l, h = expectation(q, low*low), expectation(q, high*high)
    check(abs(dist-l-h) < EPS and abs(dist-gap.sum()/p) < EPS, "variance split")
    tl, th, rl, rh = parts(mt, delta, l, h)
    keep = p-mass
    check(np.min(keep) > 0, "cannot drop orbit")
    leave_delta = (p*delta-(scores[:, j]-scores[:, T]))/keep
    leave_dist = (gap.sum()-gap)/keep
    # Stress each orbit's published RMSE by +/- 1e-9 m. Also applies to every deletion.
    tol = 2*EPS*(np.sqrt(scores[:, j]/mass).max()+np.sqrt(scores[:, T]/mass).max()+EPS)
    out = dict(mt_m2=mt, mj_m2=mj, delta_m2=delta, distance_m2=dist,
               trend_m2=l, remainder_m2=h, rmse_stress_m2=tol,
               trend_only_lo=tl, trend_only_hi=th, remainder_only_lo=rl, remainder_only_hi=rh)
    for key, a in [("slope", 0.), ("q25", .25), ("q50", .5), ("q75", .75)]:
        v = blend(delta, dist, a) if a else delta-dist
        leave = blend(leave_delta, leave_dist, a) if a else leave_delta-leave_dist
        out.update({key: v, key+"_drop_min": leave.min(), key+"_drop_max": leave.max()})
    return out


def costs(b, c, j):
    gains = b.sums["cap"+str(c)]
    return float((gains[:, j]-gains[:, T]).sum())


def price(b, c, j, w, d, low, high):
    gain = costs(b, c, j)
    k = np.minimum(c, np.abs(d))
    mass = win_bound(w, k, gain)
    u = expectation(w, np.minimum(c, np.abs(low)))
    v = expectation(w, np.minimum(c, np.abs(high)))
    a, z = bounded_split(gain, u, v)
    return dict(cap_m=c, gain_m=gain, conditional_m=gain/b.p, capacity_m=expectation(w, k),
                win_mass_floor=mass, win_conditional_floor=mass/b.p,
                trend_lo_m=a, trend_hi_m=z, remainder_lo_m=gain-z, remainder_hi_m=gain-a)


def footprint(x, j, c):
    disc, point = x.modes["disc"], x.modes["point"]
    common, extra = disc.ok, point.ok & ~disc.ok
    a, b, e = disc.v[common], point.v[common], point.v[extra]
    w = x.w[common]

    def radius(y):
        return np.minimum(c, np.abs(y))

    only = expectation(x.w[extra], radius(e[:, j]-e[:, T]))
    readout_bound = radius(b[:, j]-a[:, j])+radius(b[:, T]-a[:, T])
    method_bound = radius(a[:, j]-a[:, T])+radius(b[:, j]-b[:, T])
    joint = expectation(w, np.minimum(readout_bound, method_bound))
    gd, gp = costs(disc, c, j), costs(point, c, j)
    lo, hi = bounded_split(gp-gd, joint, only)
    return dict(cap_m=c, disc_m=gd, point_m=gp, only_bound_m=only, common_bound_m=joint,
                effect_lo_m=lo, effect_hi_m=hi, common_point_lo_m=gd+lo, common_point_hi_m=gd+hi,
                t_shift_mae_m=expectation(w, np.abs(a[:, T]-b[:, T]))/disc.p,
                j_shift_mae_m=expectation(w, np.abs(a[:, j]-b[:, j]))/disc.p)


def shapes(rows, site, mode, w, z, fit, length):
    for band, index in [("all", length > 0), ("le50", length <= 50), ("gt50", length > 50)]:
        p = w[index].sum()
        for j, method in enumerate(METHODS):
            def rms(h):
                if p == 0:
                    return None  # registered band absent, not zero relief
                return np.sqrt(expectation(w[index], h[index, j]**2)/p)
            rows.append(dict(site=site, readout=mode, method=method, band=band, edges=int(index.sum()),
                             mass=p, rms_m=rms(z), trend_rms_m=rms(fit), remainder_rms_m=rms(z-fit)))


def analyze(x, rows):
    disc, point = x.modes["disc"], x.modes["point"]
    info = dict(x.info)
    for category, idx in [("both", disc.ok & point.ok), ("point_only", point.ok & ~disc.ok),
                          ("disc_only", disc.ok & ~point.ok), ("neither", ~disc.ok & ~point.ok)]:
        info[category] = dict(edges=int(idx.sum()), mass=float(x.w[idx].sum()))
    for kind in MODES:
        b = x.modes[kind]
        ok = b.ok
        w, z = x.w[ok], b.v[ok]
        q = w/b.p
        fit, diag = trend(x.win[ok], x.es[ok], w, z)
        info[kind] = dict(diag, edges=int(ok.sum()), mass=b.p)
        shapes(rows["shapes"], x.site, kind, w, z, fit, x.length[ok])
        m = b.sums["mse"].sum(axis=0)/b.p
        mae = b.sums["mae"].sum(axis=0)/b.p
        for j in ALT:
            keys = dict(site=x.site, readout=kind, method=METHODS[j])
            d, low = z[:, j]-z[:, T], fit[:, j]-fit[:, T]
            high = d-low
            check(abs(mae[j]-mae[T]) <= expectation(q, np.abs(d))+EPS, "MAE")
            rows["risk"].append(dict(keys, delta_mae_m=mae[j]-mae[T],
                                     **risk(q, w, x.tr[ok], x.tracks, d, low, high, b.sums["mse"], j)))
            if j != P:
                rows["amplitude"].append(dict(keys, **amp_control(q, z[:, j], z[:, T], z[:, P], m[j], m[T], m[P])))
            for c in CAPS:
                rows["prices"].append(dict(keys, **price(b, c, j, w, d, low, high)))
                if kind == "disc":
                    rows["footprint"].append(dict(site=x.site, method=METHODS[j], **footprint(x, j, c)))
    return info


def table(rows):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            check(np.isfinite(v), "number")
            return "0" if abs(v) < 1e-12 else format(v, ".11g")
        return v
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: fmt(v) for k, v in row.items()})
    return out.getvalue().encode()


def compute():
    rows = {k: [] for k in ("shapes", "risk", "prices", "footprint", "amplitude")}
    sites = {site: analyze(data_for(site), rows) for site in CONFIG}
    out = {k+".csv": table(v) for k, v in rows.items()}
    out["summary.json"] = encode(dict(schema="R091.1", public_revision=REV, traditional_sha256=IMPLEMENTATION,
                                      inputs_support=sites, rows={k: len(v) for k, v in rows.items()},
                                      sha256_lf={k: sha(v) for k, v in out.items()}))
    return out


def run(command):
    ap = ArgumentParser(description=command.__doc__)
    ap.add_argument("--emit", action="store_true", help="first write only, existing outputs refused")
    args = ap.parse_args()
    outputs = command()
    if args.emit:
        check(not any((HERE/key).exists() for key in outputs), "existing outputs")
    for key, data in outputs.items():
        target = HERE/key
        if args.emit:
            with target.open("xb") as f:
                f.write(data)
        else:
            check(target.read_bytes().replace(b"\r\n", b"\n") == data, key)
        print("wrote" if args.emit else "verified", key, sha(data)[:12])


if __name__ == "__main__":
    run(compute)
