"""Exact continuous support graph by monotone row crossings, conditional on interval separation."""
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from support_split.build import I, R, basis, cameras, enclose, linear, matrix, plus, times
from support_split.layout import require, points
from support_split.report import graph, count, solve
from support_split.support import record
from bounds import dot


def _direct(c, b, i, row, h):
    # At a specified detector row the residual in radial height is affine.
    m = matrix(c, row)
    radial = tuple(v[i] for v in b)
    p = plus(times(radial, R), -c._p0)
    z = -linear(m[0], p)/dot(m[0][1:], radial)
    require((z.l > h[0]) & (z.u < h[-1]), "crossing not isolated")
    y, d = (linear(q, p) + dot(q[1:], radial)*z for q in m[1:])
    require(d.l > 0, "back face")
    q = c.f*y/d
    return 2*q/(1 + (1 - 4*c.k*q*q).sqrt())/c.pitch + c.bore - 1


def runs(cert, xy, h, pad):
    c = cert.c
    trial = c.project(xy[:, :1], xy[:, 1:2], h[[0, -1]], min_margin=64.)
    require(trial.valid, "endpoints")
    u, v = enclose(cert, xy, h[[0, -1]], trial.line)
    b = basis(*xy.T)[0]
    row0 = np.argmin(v.l, axis=1)
    ids = np.arange(len(xy))
    vlo, vhi = v[ids, row0], v[ids, 1 - row0]
    require(vlo.u < vhi.l, "unresolved monotone direction")
    bottom, top = vlo - pad, vhi + pad
    lo, hi = np.floor(bottom.l), np.ceil(top.u)
    require((lo == np.floor(bottom.u)) & (hi == np.ceil(top.l)), "uncertain endpoint row")
    rows = np.arange(int(lo.min()), int(hi.max()) + 1)
    i, j = np.nonzero((lo[:, None] <= rows) & (rows <= hi[:, None]))
    r = rows[j]

    def columns(upper):
        target = r + (1 + pad if upper else -1 - pad)
        if upper:
            at_end, interior = target > vhi.u[i], target < vhi.l[i]
            q = 1 - row0[i]
        else:
            at_end, interior = target < vlo.l[i], target > vlo.u[i]
            q = row0[i]
        require(at_end | interior, "row touches an uncertain endpoint")
        x = u[i, q]
        if np.any(interior):
            cut = _direct(c, b, i[interior], target[interior], h)
            x.l[interior], x.u[interior] = cut.l, cut.u
        return x

    left, right = columns(False), columns(True)
    low = I(np.minimum(left.l, right.l), np.minimum(left.u, right.u)) - pad
    high = I(np.maximum(left.l, right.l), np.maximum(left.u, right.u)) + pad

    def encode(a, d):
        l = np.full((len(xy), len(rows)), 100000, dtype=np.int32)
        z = np.full_like(l, -1)
        l[i, j], z[i, j] = np.floor(a), np.ceil(d)
        return rows, l, z

    inner = encode(low.u, high.l)
    outer = encode(low.l, high.u)
    uncertain = sum(int((a != b).sum()) for a, b in zip(inner[1:], outer[1:]))
    out = record(outer)
    if uncertain:
        inside = record(inner)
        require(inside["edges"] == out["edges"], "unresolved inter-phase edge")
        out["within_lower"] = inside["within"]
    out["ambiguous_limits"] = uncertain
    return out


def witness_check(cert, xy, h, item):
    w = item["witnesses"]
    require(len(w) == sum(int(m, 16).bit_count() for m in item["edges"]), "witness count")
    if not w:
        return 0
    i, j, col, row, ia, ib = np.array(w).T
    require(len(set(zip(i, j))) == len(i), "duplicate")
    require(all(int(item["edges"][a], 16) >> int(b) & 1 for a, b in zip(i, j)), "not an edge")
    idx = np.r_[i, 49 + j]
    target = np.tile(np.column_stack((col, row)), (2, 1))
    xyz = xy[idx]
    z = h[np.r_[ia, ib]]
    p = cert.c.project(*xyz.T, z, min_margin=64.)
    require(p.valid, "witness invalid")
    uv = np.stack((p.sample, p.line), axis=1)
    require((np.floor(uv) <= target) & (target <= np.ceil(uv)), "witness lacks positive weight")
    a, b = enclose(cert, xyz, z[:, None], p.line[:, None])
    for coord, value in zip((a, b), target.T):
        require((coord.l[:, 0] > value - 1) & (coord.u[:, 0] < value + 1), "real witness uncertain")
    return len(w)


def subset(smaller, larger):
    return all((int(a, 16) & ~int(b, 16)) == 0 for a, b in zip(smaller, larger, strict=True))


def main():
    import psutil
    start = perf_counter()
    heights, certs = cameras()
    source = [json.loads(s) for s in (HERE/"graphs.jsonl").read_text(encoding="ascii").splitlines()]
    results = []
    checked = 0
    for row in source:
        k, width = row["k"], row["width"]
        for name in ("original", "uniform", "bands"):
            xy = points(k, width, name, sum(row["slopes"])/2)
            h = heights[k]
            for cert, tr in zip(certs, row[name]):
                if "grid" in tr:
                    checked += witness_check(cert, xy, h, tr["grid"])
            for pad in (0., .25):
                exact = [runs(c, xy, h, pad) for c in certs]
                for tr, er in zip(row[name], exact):
                    if "grid" in tr:
                        require(subset(tr["grid"]["edges"], er["edges"]), "witnesses omitted")
                    require(subset(er["edges"], tr["outer"]["edges"]), "outside outer")
                g = graph([x["edges"] for x in exact])
                ref = next((key for key in ("grid", "outer") if key in row[name][0] and
                            g == graph([t[key]["edges"] for t in row[name]])), None)
                # For different merged graphs retain the complete optimum evidence.
                sol = solve(g, xy - [0., 256*k], name == "original") if ref is None else ref
                results.append(dict(tag=(k, width, name, pad), tracks=exact, edges=count(g), solution=sol))
        if width == 16:
            print(k, round(perf_counter() - start, 2), "s", flush=True)
    require(len(results) == 360, "denominator")
    text = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in results)
    path = HERE/"continuous.jsonl"
    require(sys.argv[1:] in ([], ["--record"]), "continuous.py [--record]")
    if "--record" in sys.argv:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    else:
        require(path.read_text("ascii") == text, "continuous replay")
    print("certified witnesses", checked, "peak_MiB", psutil.Process().memory_info().peak_wset/2**20)


if __name__ == "__main__":
    main()
