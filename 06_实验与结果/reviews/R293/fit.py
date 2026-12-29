"""Leave one whole band out, using small sufficient statistics."""
import numpy as np

from geometry import local


# Columns: intercept, normalized x/y, log DN30, log DN270, p, q,
# then log DN270 translations (if present). Never regress on columns 5 and 6.
F = ("mean", "i30", "i270", "ratio", "pair", "xy", "xy30", "xy270", "xyr", "xypair")
JITTER = ("xm", "xp", "ym", "yp")


def design(dim, model, index=4):
    e = np.eye(dim)
    a = [e[0]]
    if model.startswith("xy"):
        a.extend(e[1:3])
    if model in ("ratio", "xyr"):
        a.append(e[3]-e[index])
    elif model in ("i30", "xy30"):
        a.append(e[3])
    elif model in ("i270", "xy270"):
        a.append(e[index])
    elif model in ("pair", "xypair"):
        a.extend([e[3], e[index]])
    elif model not in ("mean", "xy"):
        raise ValueError("unknown model")
    return np.column_stack(a)


def models(group):
    if group == "jitter":
        # Training index stays 4. Only the test view is translated.
        return [("ratio", "ratio", 4, 4)] + [
            (label, "ratio", 4, j) for j, label in enumerate(JITTER, 7)]
    if group == "lag":
        return [("ratio", "ratio", 4, 4), ("lag128", "ratio", 7, 7)]
    return [(name, name, 4, 4) for name in F]


def axis(site, yaw=0):
    g = local(site, yaw=yaw)[1]
    g /= np.linalg.norm(g)
    return np.column_stack((np.eye(2), g, [-g[1], g[0]]))


def residual(train, test, spec, axes):
    """Predict (p,q) by OLS. Negative roundoff is clamped only at squared zero."""
    _, model, i, j = spec
    dim = len(train)
    d = design(dim, model, i)
    m = d.T@train@d
    if np.linalg.matrix_rank(m, tol=1.e-12*np.linalg.norm(m, 2)) < len(m):
        return None, None
    beta = np.linalg.solve(m, d.T@train[:, 5:7])
    transform = (np.eye(dim)[:, 5:7]-design(dim, model, j)@beta) @ axes
    err = np.sum(transform*(test@transform), axis=0)
    if not np.isfinite(err).all() or err.min() < -1.e-7:
        raise ValueError("ill-conditioned residual")
    return np.maximum(0., err), beta[-1]


def describe(site, g):
    """Held-band associations only. These are not used to centre predictions."""
    n = g[0, 0]
    d = design(len(g), "ratio")[:, 1]
    targets = np.eye(len(g))[:, 5:7] @ np.column_stack(
        [axis(site), axis(site, -10)[:, 2], axis(site, 10)[:, 2]])
    c = g-np.outer(g[0], g[0])/n
    v = d@c@d
    out = {}
    for name, h in zip(("p", "q", "along", "across", "yaw_m10", "yaw_p10"), targets.T, strict=True):
        u = h@c@h
        out["r_"+name] = float((d@c@h)/np.sqrt(v*u)) if min(v, u) > 1.e-10 else None
        if name in ("p", "q", "along", "across"):
            out["sd_"+name] = float(np.sqrt(max(0., u/n)))
    out["sd_ratio"] = float(np.sqrt(max(0., v/n)))
    return out


def divide(a, b):
    return 1.-float(a/b) if b > 1.e-12 else None


def scores(out, meta, grams):
    primary = meta["group"] == "main"
    axes = axis(meta["site"])
    specs = models(meta["group"])
    total = sum(grams)
    records = {m[0]:[] for m in specs}
    for fold, test in enumerate(grams):
        train = total-test
        n, nt = int(test[0, 0]), int(train[0, 0])
        base = dict(**meta, fold=fold, test=n, train=nt)
        ok = n >= 256 and nt >= 1000
        if primary:
            out["bands"].append(dict(**base, **(describe(meta["site"], test) if ok else {})))
        if ok:
            mean, _ = residual(train, test, ("mean", "mean", 4, 4), axes)
        for spec in specs:
            name = spec[0]
            err, beta = residual(train, test, spec, axes) if ok else (None, None)
            status = "small" if not ok else "rank" if err is None else "ok"
            if primary:
                row = dict(**base, model=name, status=status)
                if err is not None:
                    row.update(sse_p=err[0], sse_q=err[1], sse_along=err[2], sse_across=err[3],
                               skill=divide(err[:2].sum(), mean[:2].sum()))
                    if name in ("ratio", "xyr", "i30", "i270"):
                        row.update(coef_p=beta[0], coef_q=beta[1], coef_along=beta@axes[:, 2])
                out["folds"].append(row)
            records[name].append((status, n, err, mean if ok else None))
    for model, trials in records.items():
        good = [v for v in trials if v[0] == "ok"]
        rank = sum(1 for v in trials if v[0] == "rank")
        n = sum(v[1] for v in good)
        row = dict(**meta, model=model, eligible=int(total[0, 0]), used=n, folds=len(good),
                   rank_fail=rank, test_folds="".join(str(k) for k, r in enumerate(trials) if r[0] == "ok"))
        if good:
            err, baseline = (sum(v[i] for v in good) for i in (2, 3))
            for key, a, b in zip(("p", "q", "along", "across"), err, baseline, strict=True):
                row["skill_"+key] = divide(a, b)
            a, b = err[:2].sum(), baseline[:2].sum()
            row.update(sse=a, sse0=b, rmse=np.sqrt(a/n), skill=divide(a, b))
        out["scores"].append(row)


def summarize(out, meta, data, band, mask):
    grams = []
    for fold in range(6):
        part = data[mask & (band == fold)]
        g = part.T@part
        grams.append(g)
        if meta["group"] == "main" and len(part) >= 16:
            row = {f"m{i}{j}":g[i, j] for i in range(7) for j in range(i, 7)}
            out["moments"].append(dict(**meta, fold=fold, **row))
    scores(out, meta, grams)
