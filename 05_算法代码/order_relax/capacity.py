"""Post-registration follow-up: projected overlap capacities. Exact arithmetic only."""
from fractions import Fraction as F
import json
from model import Model, weights, require, total, physical_check
from check import HERE, verify, unpack, summary
from scenes import suite


def bound(m, i, j):
    """Upper bounds for T_i(j-i), T_j(j-i), respectively. May be negative."""
    u, s, (a, b) = m.events[i]
    v, t, (c, d) = m.events[j]
    if not hasattr(m, "feedback"):
        return tuple(v-u+b-c+abs(t-s)*(m.case.H+m.case.L*max(map(abs, m.box[k]))) for k in (j, i))
    # Second pass: use a verified interval only. Height at x differs by at most L*|x|.
    peak = max((t-s)*h for h in m.feedback)
    return tuple(v-u+b-c+peak+abs(t-s)*m.case.L*max(map(abs, m.box[k])) for k in (j, i))


def sides(m):
    right, left = {}, {}
    for r, view in zip(m.routes, m.case.views):
        for k, (lo, hi) in enumerate(view.mass):
            width = view.edges[k+1]-view.edges[k]
            item = (width, (hi, width-lo), weights(view.slope, m.case.L))
            right[r[k]] = left[r[k+1]] = item
    return right, left


def converted(own, other):
    # On a subset, each colour's projected mass is bounded by either entire pixel.
    ratio = max(x/y for x, y in zip(own[2], other[2]))
    return total(min(a, b*ratio) for a, b in zip(own[1], other[1]))


def inequalities(m):
    right, left = sides(m)
    for a, b in m.band:
        for i, j in ((a, b), (b, a)):
            if i not in right or j not in left:
                continue
            p, q = right[i], left[j]
            u, v = bound(m, i, j)
            if u > p[0] and v > q[0]:
                continue
            r, s = converted(p, q), converted(q, p)
            # If just one side fits, the truncated extent of the other must be
            # strictly smaller than that other width. Equality does not suffice.
            if (u > p[0] and r >= p[0]) or (v > q[0] and s >= q[0]):
                continue
            for h, cap, old in ((p, r, u), (q, s, v)):
                if cap < old:
                    yield m.difference(i, j, h[2])[0], cap
                    if cap == 0:
                        yield from m.order_rows([(j, i)])


def strengthened(case, feedback=None):
    m = Model(case)
    if feedback is not None:
        lo, hi = feedback
        require(-case.H <= lo <= hi <= case.H, "invalid prior certificate")
        m.feedback = (lo, hi)
        m.bounds[0] = m.feedback
    extra = {}
    for a, b in inequalities(m):
        k = tuple(sorted(a.items()))
        extra[k] = min(extra.get(k, b), b)
    m.extra_count = len(extra)
    m.base.extend((dict(k), b) for k, b in extra.items())
    return m


def explicit_step(m, h, threshold, translation):
    """For h(x)=h-L*x and g=1{x>=threshold}, channels 1 and 3 suffice."""
    out = [h, F()]+[translation]*(len(m.case.views)-1)
    indices = {i: k for k, path in enumerate(m.routes) for i in path}
    for i, (u, s, _) in enumerate(m.events):
        t = out[1+indices[i]] if i in indices else F()
        x = (u+s*h-t)/(1+s*m.case.L)
        light = max(x-threshold, F())-max(-threshold, F())
        out.extend((F(), light, F(), x-light))
    physical_check(m, out)
    return tuple(out)


def extremes(m):
    name = m.case.name
    if name in ("AB2", "edge32", "edge64", "AB3", "third32"):
        width = F(7, 100) if len(m.case.views) == 3 else F(1, 10)
        return [explicit_step(m, F(1, 2)+sign*width, F(sign, 50), F(sign, 20))
                for sign in (-1, 1)]
    if name == "wide32":
        return [explicit_step(m, -F(3, 20), -F(1, 50), -F(3, 5)),
                explicit_step(m, F(1), F(0), F(1, 2))]
    return []


def main():
    data = json.loads((HERE/"capacity_proofs.json").read_bytes())
    ref = json.loads((HERE/"capacity_bounds.json").read_bytes())
    for case, _ in suite():
        m = strengthened(case)
        v = verify(m, unpack(data[case.name]))
        require(summary(v) == ref[case.name], "capacity proof")
        extremes(m)
        print(case.name, v["status"], ref[case.name]["outer"]["core"], ref[case.name]["attained"])


if __name__ == "__main__":
    main()
