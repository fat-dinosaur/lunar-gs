"""R107 public replay. No runs, new seeds or scores. Write records only with --record."""
import os
import sys
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import csv
import io
import json
import time
from fractions import Fraction as F
from hashlib import sha256

from transfer import (W, H, N, STEP, EDGE, DENSE, NODE, DELTA, SUB, np, need, bounds,
                      channels, masses, transfer, scan_caps, slopes, assemble, ceildiv, enclose)
from samples import disclosed, witness, verify

FLDS = ("disparity", "effective", "height")


def across(p, q):
    """Exact linear Q(P^-1(x)) for all 1/16 m samples. Return numerator and denominator in m."""
    query = DENSE*128//W
    parts = np.stack([np.searchsorted(row, query, side="right") for row in p])
    j = np.arange(N)[:, None]
    need((parts >= 1) & (parts < len(p[0])), "coverage")
    left = p[j, parts-1]
    width = p[j, parts]-left
    height = q[j, parts]-q[j, parts-1]
    num = q[j, parts-1]*width+height*(query-left)
    return num-query*width, 128*width


def effective(rows, center2, h, shifts):
    # center2 is twice the effective coordinate, in W. Evaluate T at 1/(128 W).
    x = center2-sum(shifts)*(W//128)
    i, r = np.divmod(x, 2*W)
    need((i >= -8) & (i < 40), "interpolation extent")
    return (h[rows, i+8]*(2*W-r)+h[rows, i+9]*r+(shifts[1]-shifts[0])*W)


def check_world(h, shifts, boxes, low, high, results, cuts):
    actual = boxes[:, :, 1:-1]
    need((low*2048 <= actual) & (actual <= high*2048), "integer box")
    x = np.arange(-8, 41, dtype=np.int64)*128
    p, q = x-h+shifts[0], x+h+shifts[1]
    d, den = across(p, q)
    t = effective(np.arange(N)[:, None], 2*DENSE, h, shifts)
    for code, out in results.items():
        for i, s in enumerate((1, -1)):
            need(out.height[i] >= s*h[:, 8:41]*(W//64), code+" node")
            need(out.effective[i]*128 >= s*t, code+" T")
            need(out.disparity[i]*den >= s*d*W, code+" F")
    for result in cuts:
        for i, s in enumerate((1, -1)):
            y, a, b = result[i].anchors(True)
            need(128*(b-a) >= s*effective(y, a+b, h, shifts), "correspondence outside a cut")


def slow_mass(lo, hi, upper):
    # Independent all r,l,d implementation for one row, including partial/unseen boxes.
    target = np.array([sum(map(int, hi[:j])) for j in range(N+1)])
    trial = np.zeros((N+1, N+1), dtype=np.int64)
    for r, u in enumerate(upper):
        end = max(0, int(u)-int(EDGE[-1]))
        for a, v in zip(EDGE[:-1], hi, strict=True):
            end += min(int(v), max(0, int(u-a)))
        for l in range(r+1):
            good = 7*sum(map(int, lo[l:r]))
            entry = (good-9*np.maximum(0, end-target))//7
            trial[l] = np.maximum(trial[l], entry)
    return trial


def channel_check(low, high, result):
    a, b = zip(*(channels(l, h) for l, h in zip(low, high)))
    a, b = np.stack(a), np.stack(b)
    u, v = result.u, result.v
    alpha, beta = masses(a, b, u, v)
    for k in range(2):
        aa = slow_mass(a[0, k, 14], b[1, k, 14], u[14])
        bb = slow_mass(a[1, 1-k, 14, ::-1], b[0, 1-k, 14, ::-1], EDGE[-1]+EDGE[0]-v[14, ::-1])
        need(aa == alpha[k, 14], "source prefix")
        need(bb[::-1, ::-1].T == beta[k, 14], "target prefix")


def algebra():
    # Kink counterexample, in exact rational units.
    l, d = F(-1, 2), F(5, 2)
    alpha = beta = F(9, 8)
    edge = F(13, 8)+(l+alpha-F(3, 8))*F(7, 9)
    need(edge == F(131, 72) > d-beta, "kink")
    need(d-F(1, 2) == F(3, 2)-l == alpha+F(7, 9)*beta, "sharp Lipschitz")
    need(1+F(7, 9) > 1, "nonshared material")
    for bad in (np.zeros((2, N, N), dtype=np.float64), np.full((2, N, N), 4097, np.int32)):
        try:
            bounds(bad)
        except ValueError:
            continue
        raise AssertionError("invalid codes accepted")


def metrics(case, label, scales, field, names, matrices):
    base = matrices[0]
    rows = []
    for method, data in zip(names, matrices, strict=True):
        width = data.sum(0)
        gain = base.sum(0)-width
        need(data <= base, method+" not contained in previous envelope")
        coarse = ceildiv(base, STEP).sum(0)-ceildiv(data, STEP).sum(0)
        rows.append(dict(case=case, label=label, scales=scales, field=field, method=method,
                         n=width.size, sum_width_W=int(width.sum()), sum_gain_W=int(gain.sum()),
                         strict=int((gain > 0).sum()), strict_256=int((coarse > 0).sum()),
                         max_gain_W=int(gain.max())))
        base = data
    return rows


def compute(codes, full):
    low, high = bounds(codes)
    shifted = scan_caps(low, high, effective=False, full=full)
    seed = scan_caps(low, high, effective=True, full=full)

    def run(n):
        return tuple(transfer(low[::s], high[::s], seed[i], steps=n) for i, s in enumerate((1, -1)))

    first, final = run(1), run(12)
    base = assemble(seed, shifted)
    once = assemble(seed, shifted, first)
    lip = assemble(seed, shifted, final)
    pl = assemble(seed, shifted, final, piecewise=True)
    event = slopes(np.minimum(shifted, pl.effective[..., ::SUB]+DELTA))
    maps = dict(seed=base, once=once, lip=lip, pl=pl)
    return maps, (first, final), low, high, shifted, event


def run_checks():
    algebra()
    sep = witness()
    verify("separation.json", json.dumps(sep, indent=2, sort_keys=True, default=str)+"\n")
    rows, details = [], []
    for full in (False, True):
        scales = "all" if full else "1248"
        previous = {}
        for case, label, codes, h, shifts, boxes in disclosed():
            inp = codes.astype("<i4").tobytes()
            maps, cuts, lo, hi, old, event = compute(codes, full)
            check_world(h, shifts, boxes, lo, hi, maps, cuts)
            result = b"".join(getattr(m, f).astype("<i8").tobytes() for m in maps.values() for f in FLDS)
            need(previous.setdefault(inp, result) == result, "same codes, different output")
            end = cuts[-1]
            if case == "0341":
                for i, s in enumerate((1, -1)):
                    channel_check(lo[::s], hi[::s], end[i])
                if not full:
                    public = enclose(codes)
                    for f in FLDS:
                        need(getattr(public, f) == getattr(maps["pl"], f), "public API")
            if label.startswith("null"):
                need(maps["pl"].height == H, "spurious constant height")
                for f in ("effective", "disparity"):
                    need(getattr(maps["pl"], f) == H+DELTA, "spurious constant correspondence")
            for field in FLDS:
                names = list(maps)
                arrays = [getattr(m, field) for m in maps.values()]
                if field == "height":
                    names = ["shifted", "seed", "once", "lip", "event", "pl"]
                    arrays = [old, *arrays[:-1], event, arrays[-1]]
                rows.extend(metrics(case, label, scales, field, names, arrays))
            details.append(dict(scales=scales, case=case, label=label,
                                codes_sha256=sha256(inp).hexdigest(), output_sha256=sha256(result).hexdigest(),
                                rounds_lr=end[0].steps, rounds_rl=end[1].steps,
                                fixed=int(all(x.fixed for x in end)), pl_cuts=sum(len(x.pl[0]) for x in end)))
            print(scales, case, label, flush=True)
        need(len(previous) == 7, "unique inputs")
    return rows, details


def csv_text(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue()


if __name__ == "__main__":
    start = time.perf_counter()
    rows, details = run_checks()
    verify("width.csv", csv_text(rows))
    verify("checks.csv", csv_text(details))
    print("checks passed, seconds", round(time.perf_counter()-start, 2))
