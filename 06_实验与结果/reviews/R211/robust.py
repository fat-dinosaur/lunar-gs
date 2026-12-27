"""Move the third light while keeping the R208 measurement kernels fixed."""
from model import I, R, n, K, V3, light, factors, norm, sub, mul, LOCK, absolute
from arc import slope_ratio


def sweep(rows):
    # Compute a common decision threshold from the smallest west and east
    # multipliers, allowing the two sides to have different log margins.
    result = {}
    for name in ("pure_low", "pure_lock", "mixed_lock"):
        margins = []
        for sign in (-1, 1):
            subbands = [r for r in rows if r["name"] == name and r["center"]*sign > 0]
            assert len(subbands) == 2
            base = subbands[0]["threshold"]
            ratios = [row[key] for row in subbands for key in ("factor1", "factor2")]
            v = min(x.lo for x in ratios)
            margins.append(base+I(v, v).log())
        threshold = sum(margins)/2
        result[name] = dict(west=margins[0], east=margins[1], cutoff=threshold, eps=threshold/4)

    h = I(n(".485").lo, n(".495").hi)
    t = light(h)
    b, w = factors(t, V3)
    dt = ((h+K*t[1])/(-t[0]), K)
    bp = mul(1/h, sub(dt, b))
    wp = mul(1/(h+V3[2]), sub(dt, w))
    # At a fixed surface point, remove the common log h. Lambert and LS derivatives
    # lie in [-d-1/D3-e,d+e]. Integrating any nonnegative mixture preserves the bounds.
    d = R*norm(bp)/(1-R*norm(b))
    e = R*norm(wp)/(1-R*norm(w))
    bound = (2*d+2*e+1/(h+V3[2]))*absolute(h-LOCK)
    cert = result["mixed_lock"]["cutoff"]-bound
    assert cert.lo > n(".0401").hi, (bound, cert)
    result["lock_window"] = dict(drift=bound, distance=cert)
    # In pure LS the log(h/D3) term is common. Apply the angular derivative bound
    # from arc.py directly to the two third-image integrals on the low branch.
    hi, lo = n(".4"), n(".35")
    rates = []
    for j in range(32):
        cell = I((lo+(hi-lo)*j/32).lo, (lo+(hi-lo)*(j+1)/32).hi)
        rates.append((slope_ratio(cell)/(cell+V3[2])).hi)
    drift = I(max(rates), max(rates))*(hi-lo)
    after = result["pure_low"]["cutoff"]-drift
    assert after.lo > n(".04").hi, (drift, after)
    result["low_window"] = dict(drift=drift, distance=after)
    return result
