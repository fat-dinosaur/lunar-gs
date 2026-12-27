"""E040 restricted single-image measurement, called explicitly from the repository root."""
from argparse import ArgumentParser
from contextlib import chdir
import sys
import numpy as np

from replay import (ROOT, PUB, PID, KS, SHIFTS, MIN_N, verify, checked_inputs,
                    display, products, summarize)


def camera():
    """Use the same camera code as E038, instantiate only A1. No stereo pair call."""
    sys.path.insert(0, str(ROOT/"04_月球数据"))
    from repeat_projection.forward import Camera, geo
    sp = geo.sp
    verify(geo.ROOT == ROOT and sp.ktotal("ALL") == 0 and
           geo.identifiers("primary", "A")[0] == PID and geo.R == 1737400., "geometry")
    cams = geo.Pair()
    cams.day = geo.SOURCE["images"][PID]["day"]
    cams.paths = geo.kernel_paths(cams.day)
    model = geo.model(sp, {PID:geo.metadata(PID)})
    try:
        for path in cams.paths.values():
            sp.furnsh(path)
        for key, value in geo.CAL.items():
            name = f"INS-85610_{key}"
            try:
                verify(float(sp.gdpool(name, 0, 1)[0]) == value, "timing convention")
            except sp.utils.exceptions.NotFoundError:
                sp.pdpool(name, [value])
        raw = model.NAC(PID)
        c = Camera("primary", cams, raw)
        c._exact = None  # match repeat_projection.build boundary policy
        verify(c.pid == PID, "wrong camera")
        return c, geo
    finally:
        sp.kclear()


def grid(k):
    verify(k in KS, "k")
    x, y = np.meshgrid(np.arange(-63., 64., 2.), np.arange(-63., 64., 2.))
    offsets = np.array([(0., 0.)]+list(SHIFTS.values()))
    e, n = x.ravel()+offsets[:, :1], y.ravel()+offsets[:, 1:]
    keep = (np.maximum(abs(e), abs(n)) <= 64).all(axis=0)
    verify(keep.sum() == 3969, "common nominal grid")
    return e[:, keep], n[:, keep]+k*256


def interpolate(p, box, codes):
    y0, y1, x0, x1 = box
    verify((y1-y0, x1-x0) == codes.shape, "rectangle dimensions")
    valid = p.valid & (p.margin >= 64.01) & np.isfinite(p.sample) & np.isfinite(p.line)
    u, v = np.where(valid, p.sample, x0), np.where(valid, p.line, y0)
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    inside = valid & (x >= x0) & (x+1 < x1) & (y >= y0) & (y+1 < y1)
    a, b = x[inside]-x0, y[inside]-y0
    f, g = u[inside]-x[inside], v[inside]-y[inside]
    values = np.full(u.shape, np.nan)
    values[inside] = 3.05185094759972e-5*(
        (1-g)*((1-f)*codes[b, a]+f*codes[b, a+1]) +
        g*((1-f)*codes[b+1, a]+f*codes[b+1, a+1]))
    # Status is 0 for retained points, 1..4 in order of precedence.
    reason = np.select([~valid, ~inside, ~np.isfinite(values), values <= 0], [1, 2, 3, 4], default=0)
    return values, reason


def quantile(x, p):
    # Cross-check NumPy linear interpolation with explicit order statistics.
    q = float(np.quantile(x, p, method="linear"))
    a = sorted(x.tolist())
    j, f = divmod((len(a)-1)*p, 1.)
    lo = int(j)
    verify(abs(q-((1-f)*a[lo]+f*a[min(lo+1, len(a)-1)])) <= 1e-12, "quantile")
    return q


def rows(k, p, ratio, z, reasons):
    use = (reasons == 0).all(axis=0)
    n = int(use.sum())
    for j, name in enumerate(SHIFTS, 1):
        left, right = reasons[0], reasons[j]
        fail = np.minimum(np.where(left, left, 5), np.where(right, right, 5))
        counts = np.bincount(fail, minlength=6)
        row = dict(k=k, shift=name, edge_excluded=127, planned=3969,
                   projection=int(counts[1]), neighbor=int(counts[2]), invalid=int(counts[3]),
                   nonpositive=int(counts[4]), pair_n=int(counts[5]),
                   other_excluded=int(counts[5])-n, n=n, eligible=int(n >= MIN_N),
                   east_ratio_min=float(ratio.min()), east_ratio_max=float(ratio.max()))
        if n >= 128:
            a, b = z[0, use], z[j, use]
            d = abs(np.log(b)-np.log(a))
            verify(np.max(abs(d-np.abs(np.log(b/a)))) < 1e-12, "linear first, natural log")
            dist = np.zeros(n)
            shared = np.ones(n, bool)
            for component in (p.sample, p.line):
                u, v = component[0, use], component[j, use]
                dist += (v-u)**2
                shared &= np.maximum(np.floor(u), np.floor(v)) <= np.minimum(np.ceil(u), np.ceil(v))
            dist = np.sqrt(dist)
            row.update(shared=int(shared.sum()), px_min=float(dist.min()), px_median=quantile(dist, .5),
                       px_max=float(dist.max()), median=quantile(d, .5), p90=quantile(d, .9))
        else:
            row.update(dict.fromkeys(("shared", "px_min", "px_median", "px_max", "median", "p90")))
        yield row


def run():
    verify(ROOT == ROOT.cwd(), "project cwd")
    checked_inputs()
    sys.path.insert(0, str(PUB/"reviews/R189"))
    from readings import PIDS, boxes, rectangle, lookup
    verify(PIDS[0] == PID, "E032 first product")
    cache = ROOT.parents[2] if (ROOT.parent.name, ROOT.parent.parent.name) == ("worktrees", "local") else ROOT
    cam, geo = camera()
    table = []
    for k in KS:
        e, n = grid(k)
        p = cam.project(e, n, 0., min_margin=64.)
        _, lat = geo.coordinates("primary", e[0], n[0])
        std = geo.SOURCE["sites"]["primary"]["latitude"]
        ratio = np.cos(np.deg2rad(lat))/np.cos(np.deg2rad(std))
        box = boxes(k)[0]["bounds"]
        with chdir(cache):
            raw = rectangle(0, k)  # A1 only, exact unbuffered E032 row segments, both partitions
        z, reasons = interpolate(p, box, raw)
        good = np.isfinite(z)
        other = lookup(raw, box, p.sample[good], p.line[good])
        verify(np.allclose(z[good], other, atol=1e-15, rtol=1e-14), "E039 interpolation")
        table.extend(rows(k, p, ratio, z, reasons))
    return table


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="create missing aggregate files only")
    args = parser.parse_args()
    table = run()
    summary = summarize(table)
    display(summary)
    for path, data in products(table).items():
        if args.record and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        verify(path.read_bytes() == data, path.name)
