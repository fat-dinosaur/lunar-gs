"""Generate geometric support evidence. Execute as a script from the worktree root."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from support_split.layout import DATA, PIDS, WIDTHS, grids, points, require, tilt
from support_split.support import discrete_runs, rectangle_runs, record

# The original proof imports bounds as a top-level module. No gate package initializer.
sys.path[:0] = [str(DATA/"primary_gate"), str(DATA)]
from proof import I, R, basis, times, plus, matrix, linear, Certificate
from repeat_projection import build


def digest(cam):
    h = sha256()
    for x in (cam.knots, cam._p0, cam._m, cam._obs,
              [cam.nl, *cam.span, cam.f, cam.pitch, cam.bore, cam.k]):
        h.update(np.asarray(x, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def cameras():
    ticks, limits = grids()
    pair = build("primary", "A")
    require(set(pair) == set(PIDS), "wrong pair")
    certs = [Certificate(pair[p]) for p in PIDS]
    for p, cert in zip(PIDS, certs):
        l, h = cert.support(164, np.arange(-7, 8)*256)
        require(list(zip(l, h)) == [limits[p, k] for k in ticks], "height certificate")
    return ticks, certs


def enclose(cert, xy, heights, lines):
    # Same secant enclosure as Certificate.values; reuse radial intervals over heights.
    c = cert.c
    radial = basis(xy[:, :1], xy[:, 1:])[0]
    xyz = plus(times(radial, R + I(heights)), -c._p0)
    require((lines >= -.5) & (lines <= c.nl - .5), "bad trial row")
    x, y, z = [linear(a, xyz) for a in matrix(c, lines)]
    v = I(lines) - x/cert.slope
    y, z = y - cert.bg*x, z - cert.bz*x
    require(z.l > 0, "depth")
    p = c.f*y/z
    u = 2*p/(1 + (1 - 4*c.k*p*p).sqrt())/c.pitch + c.bore - 1
    require((u.l >= c.span[0] + 64) & (u.u <= c.span[1] - 65) &
            (v.l >= 64) & (v.u <= c.nl - 65), "insufficient margin with pad")
    return u, v


def track(cert, xy, h, discrete):
    # Single window, one track. repeat_projection internally projects <=16384 entries at once.
    idx = np.unique(np.r_[np.arange(0, len(h), 32), len(h) - 1])
    require(np.diff(h[idx]).max() <= 16, "missing slab")
    hit = cert.c.project(xy[:, :1], xy[:, 1:2], h if discrete else h[idx], min_margin=64.)
    require(hit.valid & np.isfinite(hit.sample + hit.line) & (hit.margin >= 64.), "invalid location")
    line = hit.line[:, idx] if discrete else hit.line
    u, v = enclose(cert, xy, h[idx], line)
    out = {"outer": record(rectangle_runs(u, v))}
    if discrete:
        a = record(discrete_runs(hit.sample, hit.line), (hit.sample, hit.line))
        require(all(int(m, 16) & ~int(n, 16) == 0 for m, n in zip(a["edges"], out["outer"]["edges"])),
                "outer missed digital edge")
        out["grid"] = a
    return out


def case(certs, k, width, h):
    slopes = tilt([a.c for a in certs], k)
    entry = dict(k=k, width=width, nh=len(h), end=[h[0], h[-1]], slopes=slopes)
    for name in ("original", "uniform", "bands"):
        xy = points(k, width, name, sum(slopes)/2)
        entry[name] = [track(a, xy, h, name != "uniform") for a in certs]
    return entry


def main():
    import psutil
    t = perf_counter()
    ticks, certs = cameras()
    print("tables", [digest(a.c) for a in certs], flush=True)
    if sys.argv[1:] == ["--trial"]:
        for width in WIDTHS:
            r = case(certs, 0, width, ticks[0])
            for name in ("original", "uniform", "bands"):
                for key in r[name][0]:
                    print(width, name, key, [sum(int(s, 16).bit_count() for s in tr[key]["edges"])
                                             for tr in r[name]], flush=True)
        return
    require(sys.argv[1:] in ([], ["--record"]), "run build.py [--record | --trial]")
    store = "--record" in sys.argv
    with (HERE/"graphs.jsonl").open("x" if store else "r", encoding="ascii", newline="\n") as f:
        for k, h in ticks.items():
            for width in WIDTHS:
                row = case(certs, k, width, h)
                line = json.dumps(row, allow_nan=False, separators=(",", ":"))
                if store:
                    f.write(line + "\n")
                    f.flush()
                else:
                    ref = json.loads(f.readline())
                    require(np.allclose(ref.pop("slopes"), row.pop("slopes"), atol=2e-14, rtol=0), "tilt drift")
                    require(row == ref, "geometry evidence differs")
            print(k, round(perf_counter() - t, 2), "s", flush=True)
        if not store:
            require(f.read() == "", "extra entry")
    print("peak_MiB", psutil.Process().memory_info().peak_wset / 2**20)


if __name__ == "__main__":
    main()
