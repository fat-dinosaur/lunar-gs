"""Exact L1 and second-moment identities on fixed sets, units mm and mm²."""
import numpy as np

from locked import LAMPS, need, edges


def close(a, b, message):
    need(np.allclose(a, b, atol=1.e-8, rtol=1.e-10), message)


def cov(a, b):
    return float(np.mean((a-a.mean())*(b-b.mean())))


def correlation(a, b):
    sd = a.std()*b.std()
    return cov(a, b)/sd if sd > 0 else None


def values(a, b):
    """A point uses (a,None), an edge uses the high-address minus low-address residual."""
    gap = a if b is None else b-a
    loss = abs(gap)
    hit = abs(a) > 1000.
    both = np.zeros_like(hit)
    excess = a-a.clip(-1000., 1000.)
    if b is not None:
        both = hit & (abs(b) > 1000.)
        hit = hit | (abs(b) > 1000.)
        excess = (b-b.clip(-1000., 1000.))-excess
        close(loss, abs(excess)+abs(b.clip(-1000., 1000.)-a.clip(-1000., 1000.)), "excess")
    return gap, loss, hit, both, abs(excess)


def moments(row, a, b, gap, loss, hit, both, extra):
    n = len(a)
    row.update(n=n, hit=int(hit.sum()), double_hit=int(both.sum()),
               hit_sum_mm=loss[hit].sum(), excess_sum_mm=extra.sum())
    if not n:
        return
    row.update(mae_mm=loss.mean(), bias=gap.mean(), var=gap.var(), mse=(gap*gap).mean(),
               cap20=loss.clip(max=20.).mean(), cap100=loss.clip(max=100.).mean(),
               cap1000=loss.clip(max=1000.).mean())
    close(row["mse"], row["bias"]**2+row["var"], "bias")
    if b is None:
        return
    agree = a*b > 0.
    c = np.where(agree, np.minimum(abs(a), abs(b)), 0.).mean()
    avg = .5*(abs(a).mean()+abs(b).mean())
    row.update(A=avg, C=c, same_sign=int(agree.sum()), corr=correlation(a, b), cov=cov(a, b),
               mean_i=a.mean(), mean_j=b.mean(), var_i=a.var(), var_j=b.var())
    close(row["mae_mm"], 2*(avg-c), "L1 cancellation")
    close(row["mse"], row["bias"]**2+a.var()+b.var()-2*row["cov"], "pair covariance")


def compare(out, meta, start, after, mask, tag):
    x, y = start[mask], after[mask]
    d = abs(y)-abs(x)
    n = len(d)
    row = dict(**meta, change=tag, n=n, improved=int((d < 0).sum()), worsened=int((d > 0).sum()),
               pos_sum=d.clip(min=0.).sum(), neg_sum=d.clip(max=0.).sum(), delta_sum=d.sum())
    if n:
        u = y-x
        relief = np.where(x*u < 0., np.minimum(abs(x), abs(u)), 0.)
        row.update(delta_mae=d.mean(), delta_median=np.median(d), delta_p90=np.quantile(d, .90),
                   abs_update=abs(u).mean(), recovered=2*relief.mean(),
                   update_sq=(u*u).mean(), cross=2*(x*u).mean(),
                   delta_mse=(y*y-x*x).mean())
        close(row["delta_mae"], row["abs_update"]-row["recovered"], "L1 update")
        close(row["delta_mse"], row["update_sq"]+row["cross"], "L2 update")
    out["updates"].append(row)


def tail_parts(out, meta, loss, hit):
    # Both methods are evaluated on all four joint cells of the exact same population.
    code = hit["M"].astype(int)+2*hit["H"]
    for k, name in enumerate(("neither", "M_only", "H_only", "both")):
        sel = code == k
        pc = loss["pc"][sel]
        row = dict(**meta, cell=name, n=int(sel.sum()), pc_sum=pc.sum())
        for method in ("M", "H"):
            y = loss[method][sel]
            d = y-pc
            row.update({method+"_sum":y.sum(), method+"_pos":d.clip(min=0.).sum(),
                        method+"_neg":d.clip(max=0.).sum(), method+"_worse":int((d > 0).sum()),
                        method+"_better":int((d < 0).sum())})
        out["joint"].append(row)


def evaluate(out, pair, scope, methods, point, links, corr=None):
    paths = {} if point is None else {"point":(np.flatnonzero(point), None)}
    for axis, (i, j) in {**paths, **links}.items():
        tag = dict(pair=pair, scope=scope, axis=axis)
        gaps, losses, hits = {}, {}, {}
        for method, e in methods.items():
            a = e.ravel()[i]*1000.
            b = None if j is None else e.ravel()[j]*1000.
            v = values(a, b)
            row = dict(**tag, method=method)
            moments(row, a, b, *v)
            out["moments"].append(row)
            gaps[method], losses[method], hits[method] = v[:3]
        if scope == "single":
            tail_parts(out, tag, losses, hits)
        if "pc" in gaps:
            raw, pc = gaps["raw"], gaps["pc"]
            compare(out, tag, raw, pc, slice(None), "all")
            if j is not None and scope == "single":
                delta = corr.ravel()
                high = abs(delta[j]-delta[i]) > .25
                compare(out, tag, raw, pc, high, "J_gt")
                compare(out, tag, raw, pc, ~high, "J_le")


def sharing(out, s, mask, links):
    for axis, (i, j) in {"point":(np.flatnonzero(mask), None), **links}.items():
        for method in ("raw", "pc"):
            x, y = [v[method].ravel()[i]*1000. for v in s.errors[:2]]
            if j is not None:
                x, y = [v[method].ravel()[j]*1000.-a for v, a in zip(s.errors[:2], [x, y], strict=True)]
            row = dict(site=s.site, axis=axis, method=method, n=len(i))
            if len(i):
                row.update(corr=correlation(x, y), cov=cov(x, y), mean30=x.mean(), mean270=y.mean(),
                           var30=x.var(), var270=y.var(), mae_between=abs(x-y).mean(),
                           mse_between=np.mean((x-y)**2))
                close(row["mse_between"], (x.mean()-y.mean())**2+x.var()+y.var()-2*row["cov"], "lamps")
            out["sharing"].append(row)


def study(out, s, ends):
    lower = s.regions["lower"]
    joint = lower & s.fine[0] & s.fine[1]
    common, _ = edges(ends, joint)
    sharing(out, s, joint, common)
    # Station methods have one output. On the common set count them only once.
    evaluate(out, s.site+"_shared", "both", {m:s.errors[0][m] for m in ("M", "H", "F")},
             joint, common)
    for i, label in enumerate(LAMPS):
        pair = s.site+"_"+label
        one = lower & s.fine[i]
        single, matched = edges(ends, one)
        e = s.errors[i]
        evaluate(out, pair, "single", e, one, single, s.correction[i])
        pair_methods = {k:e[k] for k in ("raw", "pc")}
        evaluate(out, pair, "both", pair_methods, joint, common)
        evaluate(out, pair, "same_start", pair_methods, None, matched)
