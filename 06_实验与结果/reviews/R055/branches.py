"""Exploratory validated continuation: cover the entire budget range by parameter tubes."""
from dataclasses import dataclass
from noisy import (S, R, I, END, pt, inflate, up, defect, norm, dual,
                   linear, preconditioner, ordered, dot, root, newton, show, digits, require,
                   equations, gaps)


@dataclass(frozen=True)
class Endpoint:
    e: int
    c: tuple
    crossing: int = -1   # Intersection of branches k and k+1; -1 means fixed budget.

    def eps(self):
        return inflate(pt(self.e), R if self.crossing >= 0 else 0)


def witness(a, b, h, k):
    """Independent seeds are obtained from the published change brackets, not fitted tangents."""
    require(a.e < b.e, "switch seed")
    guess = [(x+y)//2 for x, y in zip(a.c, b.c, strict=True)]
    *c, e = newton(guess, (a.e+b.e)//2, h, k, True)
    require(a.e+R < e < b.e-R, "switch outside observed bracket")
    eta, q, *_ = root(c, e, h, k, True)
    node = Endpoint(e, tuple(c), k)
    reports = []
    for branch in (k, k+1):
        _, j, _, _, score = equations([inflate(pt(x), R) for x in c], node.eps(), h, branch)
        slope, margin, _ = dual(j, score[0][1:], h, branch, preconditioner(j))
        require(margin > 0, "switch dual")
        reports.append(slope)
    require(reports[0].lo > reports[1].hi, "derivative kink")
    return node, dict(k=k, center_units=[*c, e], epsilon=show(node.eps(), 19), value=show(score[0][0]),
                      derivative_left=show(reports[0], 15), derivative_right=show(reports[1], 15),
                      q=digits(q, 25, True), eta=digits(eta, 32, True))


def endpoint_data(node, h, k):
    x = [pt(t) for t in node.c]
    f, j, *_ = equations(x, node.eps(), h, k)
    _, _, q, t, a = equations([inflate(t, R) for t in x], node.eps(), h, k)
    vals = {key: z[0] for key, z, _ in gaps(node.eps(), h, k, q, t, a)}
    return f, j, vals, a[0][0]


def tube(left, right, h, k):
    l, u = left.eps(), right.eps()
    require(l.hi < u.lo and left.crossing in (-1, k-1) and right.crossing in (-1, k), "order")
    f0, j0, v0, a0 = endpoint_data(left, h, k)
    f1, _, v1, _ = endpoint_data(right, h, k)
    b = preconditioner(j0)
    # ||F along the candidate chord - linear interpolation of endpoint residuals||_inf
    # <= (8/8) sum_i |dr_i|^2. Budget enters linearly.
    shift = sum((x-y)**2 for x, y in zip(left.c, right.c, strict=True))
    error = max(dot(row, f).mag() for f in (f0, f1) for row in b)+up(norm(b)*shift, S*S)
    radius = 2*error+2*R
    box = [I(min(x, y)-radius, max(x, y)+radius) for x, y in zip(left.c, right.c, strict=True)]
    ordered(box)
    ep = I(l.lo, u.hi)
    _, j, q, t, scores = equations(box, ep, h, k)
    rho = norm(defect(b, j))
    require(2*rho < S, "tube contraction")
    slope, margin, _ = dual(j, scores[0][1:], h, k, b)
    require(margin > 0 and slope.lo > 2*S and a0.lo > 34*S//1000
            and a0.lo > (slope*ep).hi, "tube dual")
    velocity = linear(b, j, [pt(4*S if i > h+k else 0) for i in range(1, len(box)+1)])
    boundary = {}
    mins = []
    for key, z, partial in gaps(ep, h, k, q, t, scores):
        d = sum((v*w for v, w in zip(velocity, z[1:], strict=True)), pt(partial*S))
        if left.crossing >= 0 and key == "cap"+str(h+k):
            # At this switch the released Q is exactly 4 epsilon.
            require(v0[key].lo <= 0 <= v0[key].hi and v1[key].lo > 0 and d.lo > 0, "released cap")
            boundary[key] = show(d, 12)
        elif right.crossing >= 0 and key == "A"+str(k+1):
            require(v1[key].lo <= 0 <= v1[key].hi and v0[key].lo > 0 and d.hi < 0, "entering score")
            boundary[key] = show(d, 12)
        else:
            # Integrate the signed derivative from either endpoint.
            width = ep.hi-ep.lo
            floor = max(v0[key].lo+min(0, d.lo)*width//S, v1[key].lo-max(0, d.hi)*width//S-1)
            require(floor > 0, "unresolved "+key)
            mins.append(floor)
    require(len(boundary) == int(left.crossing >= 0)+int(right.crossing >= 0), "missing crossing")
    return dict(k=k, left=left.e, right=right.e, radius=radius, contraction=digits(rho, 15, True),
                dual_min=digits(margin, 17), primal_min_excluding_crossings=digits(min(mins), 17),
                slope=show(slope, 12), boundary_derivatives=boundary)


def cover(left, right, h, k, boxes, midpoints, level=0):
    try:
        boxes.append(tube(left, right, h, k))
    except ArithmeticError as fail:
        if level >= 14:
            raise
        mid = (left.e+right.e)//2
        guess = [(x+y)//2 for x, y in zip(left.c, right.c, strict=True)]
        c = newton(guess, mid, h, k)
        root(c, mid, h, k)
        node = Endpoint(mid, c)
        midpoints.append(dict(budget=mid, k=k, center_units=c, split_reason=str(fail)))
        cover(left, node, h, k, boxes, midpoints, level+1)
        cover(node, right, h, k, boxes, midpoints, level+1)


def continuous(curve, h):
    """curve contains the ordered (k, certified point) pairs. Add validated junctions."""
    midpoints, boxes, changes = [], [], []
    for (k, a), (k2, b) in zip(curve, curve[1:]):
        if k2 == k:
            cover(a, b, h, k, boxes, midpoints)
        else:
            require(k2 == k+1, "nonconsecutive branch")
            joint, report = witness(a, b, h, k)
            changes.append(report)
            cover(a, joint, h, k, boxes, midpoints)
            cover(joint, b, h, k+1, boxes, midpoints)
    require(boxes[0]["left"] == 0 and boxes[-1]["right"] == END
            and all(x["right"] == y["left"] for x, y in zip(boxes, boxes[1:])), "tube gap")
    return dict(crossings=changes, splits=midpoints, tubes=boxes)
