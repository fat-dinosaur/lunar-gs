"""R281: same-address, two-light changes and conditional label sensitivity."""
from fractions import Fraction
from itertools import product
import numpy as np
from source import METHODS, need
from counts import masks, quotient

# Round separate absolute residuals to integer ticks (2^-24 m).
# Any difference of two rounded residuals is within one tick of the input difference.
UNIT = 2**24
COMPARISONS = [("raw", k) for k in METHODS[1:]] + [
    ("PC7", "AS"), ("PC7", "AL"), ("AS", "AL"), ("IL", "AL"), ("BL", "AL")]


def shared(site, data, layers, hits):
    """Shared addresses keep both records. Lamp-exclusive counts are reported too."""
    a, b = data
    _, i, j = np.intersect1d(a["id"], b["id"], assume_unique=True, return_indices=True)
    need(np.array_equal(a["zone"][i], b["zone"][j]) and
         np.array_equal(a["truth"][i], b["truth"][j]), "linked station")
    chart, light = [], []
    for zone, sel in masks(a["zone"][i]):
        idx = [i[sel], j[sel]]
        n = int(sel.sum())
        z = dict(station=site, zone=zone, common=n)
        for lamp, d in zip(("30", "270"), data):
            eligible = dict(masks(d["zone"]))[zone]
            z["exclusive_"+lamp] = int(eligible.sum())-n
            z["exclusive_gross_"+lamp] = int((eligible & d["gross"]).sum())
        both_fine = a["fine"][idx[0]] & b["fine"][idx[1]]
        ga, gb = a["gross"][idx[0]], b["gross"][idx[1]]
        z.update(both_fine=int(both_fine.sum()), both_gross=int((ga & gb).sum()),
                 gross_30_only=int((ga & ~gb).sum()), gross_270_only=int((gb & ~ga).sum()))
        for lamp, sub, g, h in zip(("30", "270"), idx, layers, hits, strict=True):
            bad = g["gross"][sub]
            z["exclusive_gross_"+lamp] -= int(bad.sum())
            for measure in ("old_px", "T_px", "old_m", "T_m"):
                z[measure+"_on_gross_"+lamp] = int(h[measure][sub][bad].sum())
            z["rescued_"+lamp] = int(g["rescued"][sub].sum())
        chart.append(z)
        for method in METHODS:
            event = dict(station=site, zone=zone, method=method, common=n,
                         both_fine=int(both_fine.sum()))
            for lamp, d, sub in zip(("30", "270"), data, idx, strict=True):
                err = abs(d[method][sub]-d["truth"][sub])
                new = (err > 1) & ~d["gross"][sub]
                event["mae_mm_"+lamp] = quotient(float(err.sum())*1000,n)
                event["fine_mae_mm_"+lamp] = quotient(float(err[both_fine].sum())*1000,
                                                        int(both_fine.sum()))
                event["gross_"+lamp] = int((err > 1).sum())
                event["new_"+lamp] = int(new.sum())
            light.append(event)
    return chart, light


def changes(d, groups, hits):
    """Integer contributions for two conditional terrain envelopes."""
    for old, new in COMPARISONS:
        a = abs(d[old]-d["truth"])
        b = abs(d[new]-d["truth"])
        need(max(float(a.max()),float(b.max())) < 100., "sensitivity scale")
        delta = np.rint(UNIT*a).astype(np.int64) - np.rint(UNIT*b).astype(np.int64)
        for s in ("all", "fine"):
            yield ("MAE_mm", s, old, new), groups[s], delta
        if old == "raw":
            bad = b > 1
            yield ("gross_saved_pp","all",old,new), groups["all"], groups["gross"].astype(int)-bad
            yield ("new_pp","non_gross",old,new), ~groups["gross"], bad.astype(int)
    for s in ("all", "fine", "gross", "rescued", "both", "big", "outside", "new"):
        for unit in ("px","m"):
            now = hits["T_"+unit].astype(int)
            yield ("supply_"+unit+"_pp",s,"old","T"), groups[s], now-hits["old_"+unit]
            if s in ("gross","rescued","both"):
                yield ("rate_"+unit+"_pp",s,"zero","T"), groups[s], now


def contributions(site, data, layers, hits):
    """For each optional native address store two eligibility bits and contributions."""
    optional = [np.flatnonzero((d["zone"]==1)|(d["zone"]==3)) for d in data]
    addresses = np.union1d(*[d["id"][ix] for d,ix in zip(data, optional)])
    loc = [np.searchsorted(addresses, d["id"][ix]) for d,ix in zip(data,optional)]
    tags = np.full(len(addresses), -1, dtype=np.int8)
    for d, ix, cols in zip(data,optional,loc):
        val = d["zone"][ix]
        need(np.all((tags[cols]==-1)|(tags[cols]==val)), "shared tags")
        tags[cols] = val
    need((tags>=0).all(), "coverage")
    streams = [changes(*triplet) for triplet in zip(data,layers,hits,strict=True)]
    out = {}
    for lines in zip(*streams, strict=True):
        key = lines[0][0]
        need(lines[1][0]==key, "same measure")
        # Columns are the two lamp numerators, then the two denominators.
        base = np.zeros(4, np.int64)
        extra = np.zeros((len(addresses),4), np.int64)
        for i, (_, q, cost) in enumerate(lines):
            must = q & (data[i]["zone"]==0)
            base[i] = cost[must].sum()
            base[i+2] = must.sum()
            is_live = q[optional[i]]
            extra[loc[i],i] = cost[optional[i]] * is_live
            extra[loc[i],i+2] = is_live
        out[key] = (site,base,extra,tags)
    return out


def optimum(a0, w0, a, w, sign):
    """Minimise (sign=+1) or maximise (sign=-1) a ratio. Return an attaining subset."""
    valid = np.flatnonzero(w>0)
    if w0==0 and not len(valid):
        return None, valid
    need(np.all((w>=0)&(w<=2)) and not np.any(a[w==0]), "prefix weights")
    a0, w0 = int(a0), int(w0)
    if not len(valid):
        return Fraction(a0, w0), valid
    # 2/w is 1 or 2. Bounds on error and the fixed total size keep int64 safe.
    keys = (a[valid]*sign)*(2//w[valid])
    order = valid[np.argsort(keys, kind="stable")]
    sums = np.r_[a0, a0+np.cumsum(a[order])]
    size = np.r_[w0, w0+np.cumsum(w[order])]
    start = int(w0==0)
    i = int(np.argmin(sign*sums[start:]/size[start:]))+start
    # Check true optimality by integer cross-products, including both sides of a tie.
    def cross(j):
        k = order[j]
        return sign*(int(a[k])*int(size[i])-int(w[k])*int(sums[i]))
    while i>start and cross(i-1)>0:
        i -= 1
    while i<len(order) and cross(i)<0:
        i += 1
    need((not i or cross(i-1)<=0) and (i==len(order) or cross(i)>=0), "ratio optimum")
    return Fraction(int(sums[i]),int(size[i])), order[:i]


def tighter(base, extra, sign, outer, candidates):
    """Bound the two-lamp mean using four corners of the inverse-size box (NOTE.md)."""
    scale = 128
    min_n = base[2:]
    max_n = min_n+extra[:,2:].sum(axis=0)
    # Each address has weights 0 or 1 per lamp. Products below are int64
    # only per address. Aggregated dot products use Python integers.
    need(min_n.min()>0 and max_n.max()<=1420202 and
         (np.abs(extra[:,:2]) <= 100*UNIT*extra[:,2:]).all() and
         (np.abs(base[:2]) <= 100*UNIT*base[2:]).all(), "corner size")

    def value(row):
        l,r,m,n = map(int,row)
        return (Fraction(l,m)+Fraction(r,n))/2

    def select(reference, denominators):
        r = [round(Fraction(scale*int(reference[i]), int(reference[i+2]))) for i in (0,1)]
        m,n = map(int,denominators)
        coeff = (n*(extra[:,0]*scale-r[0]*extra[:,2]) +
                 m*(extra[:,1]*scale-r[1]*extra[:,3]))
        subset = base+extra[sign*coeff<0].sum(axis=0)
        a,b,c,d = map(int,subset)
        bound = (sum(r)+Fraction(a*scale-r[0]*c,m)+Fraction(b*scale-r[1]*d,n))/(2*scale)
        return subset, bound

    anchor = min(candidates, key=lambda x: sign*value(x))
    for _ in range(4):
        row, _ = select(anchor, anchor[2:])
        if sign*value(row) >= sign*value(anchor):
            break
        anchor = row
    corners = [select(anchor, den) for den in product(*zip(min_n,max_n))]
    edge = min(sign*v for _,v in corners)
    inner = min([sign*value(anchor)] + [sign*value(row) for row,_ in corners])
    bound = max(edge, sign*outer)
    need(bound <= inner, "envelope")
    return sign*bound, sign*inner


def ranges(base, extra, equal=True):
    a0,w0 = int(base[:2].sum()), int(base[2:].sum())
    a,w = extra[:,:2].sum(axis=1), extra[:,2:].sum(axis=1)
    result = dict(required=w0, possible=w0+int(w.sum()), addresses=int((w>0).sum()))
    for sign,side in ((1,"min"),(-1,"max")):
        total = a0 + int(a[a*sign<0].sum())
        result["sum_"+side] = total
        rate, ids = optimum(a0,w0,a,w,sign)
        result["pool_"+side] = rate
        result["pool_n_"+side] = w0+int(w[ids].sum())
        # Outer equal-lamp bound from relaxing the common-address constraint.
        # Attainable equal-lamp values use the same assignment for both lamps.
        separate, outer, inner = None, None, None
        if equal and base[2:].min()>0:
            parts = [optimum(base[i],base[i+2],extra[:,i],extra[:,i+2],sign)
                     for i in range(2)]
            separate = sum(v[0] for v in parts)/2
            candidates = [base, base+extra.sum(axis=0), base+extra[ids].sum(axis=0),
                          base+extra[sign*a<0].sum(axis=0)]
            candidates.extend(base+extra[ix].sum(axis=0) for v,ix in parts)
            outer,inner = tighter(base,extra,sign,separate,candidates)
        result["eq_separate_"+side] = separate
        result["eq_outer_"+side] = outer
        result["eq_witness_"+side] = inner
    return result


def pretty(key, domain, scope, record):
    metric, layer, old, new = key
    row = dict(scope=scope, envelope=domain, metric=metric, layer=layer, before=old, after=new)
    for name, value in record.items():
        if value is None:
            row[name] = None
        elif type(value) is int:
            row[name] = None if metric=="MAE_mm" and name.startswith("sum_") else value
        else:
            row[name] = float(value * (Fraction(1000,UNIT) if metric=="MAE_mm" else 100))
    return row


def sensitivity(sites):
    need(len(sites)==3 and sites[0].keys()==sites[1].keys()==sites[2].keys(),"three stations")
    result = []
    for key in sites[0]:
        for kind in ("TP","TPU"):
            rows, bases, extras = [], [], []
            for block in sites:
                station, base, extra, tag = block[key]
                if kind=="TP":
                    extra = extra[tag==1]
                rows.append(ranges(base,extra))
                bases.append(base)
                extras.append(extra)
                result.append(pretty(key,kind,station,rows[-1]))
            pooled = ranges(sum(bases),np.concatenate(extras),equal=False)
            for k in pooled:
                if k.startswith("eq_"):
                    vals = [r[k] for r in rows]
                    pooled[k] = None if None in vals else sum(vals)/3
                elif k.startswith("sum_"):
                    need(pooled[k]==sum(r[k] for r in rows),"coupled sum")
            result.append(pretty(key,kind,"ALL",pooled))
    return result
