"""Independent follow-up for e02a3d4, after the R055 continuation was committed."""
import argparse
import hashlib
import json
import subprocess
from noisy import (HERE, ROOT, S, R, RAW, END, ONE, I, F, pt, inflate, digits, show, require,
                   equations, preconditioner, linear, dual, newton, root, add)
from branches import Endpoint, tube
from inputs import compare

REV2 = "e02a3d448afcf40226e33f262c183383a1bb7f00"


def read(name):
    require(name in {"anchors", "summary"}, "unexpected artefact")
    data = subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", "show",
                                    REV2+":01_基础知识/psf_active_set/"+name+".json"], cwd=ROOT)
    return json.loads(data), hashlib.sha256(data).hexdigest()


def derivatives(box, e, h, k):
    _, j, q, _, a = equations(box, e, h, k)
    inv = preconditioner(j)
    p = linear(inv, j, [pt(4*S if i > h+k else 0) for i in range(1, len(box)+1)])
    s, margin, b = dual(j, a[0][1:], h, k, inv)
    require(margin > 0 and 2*S < s.lo <= s.hi < 4*S, "slope")
    alpha = [ONE-sum(b[h:h+k])]+b[h:h+k]
    def along(row):
        return sum((x*y for x, y in zip(row[1:], p, strict=True)), pt(0))
    closing = [-along(add(row, a[0], -1)) for row in a[k+1:]]
    releases = [along(row) for row in q[h+1:h+k+1]]
    tail = [-v for v in b[h+k:]]
    bounds = dict(closing=min(v.lo for v in closing), alpha=min(v.lo for v in alpha),
                  **{"lambda": min(t.lo for t in tail)})
    if releases:
        bounds["released"] = min(min(v.lo, 4*S-v.hi) for v in releases)
    return bounds, s, closing, releases, tail, alpha, a[0][0]


def refine(left, right, h, k, ref, out, extra, depth=0):
    try:
        info = tube(left, right, h, k)
        r = info["radius"]
        box = [I(min(x, y)-r, max(x, y)+r) for x, y in zip(left.c, right.c, strict=True)]
        e = I(left.eps().lo, right.eps().hi)
        best, slope, *_ = derivatives(box, e, h, k)
        require(set(best) == set(ref) and all(v >= F(ref[key])*S for key, v in best.items()), "branch bound")
        out.append(dict(start=left.e, end=right.e, depth=depth, slope=show(slope, 13),
                        certified={key: digits(v, 14) for key, v in best.items()}))
    except ArithmeticError as failure:
        if depth >= 9:
            raise
        e = (left.e+right.e)//2
        c = newton([(x+y)//2 for x, y in zip(left.c, right.c, strict=True)], e, h, k)
        root(c, e, h, k)
        extra.append(dict(center=c, budget=e, reason=str(failure)))
        mid = Endpoint(e, c)
        refine(left, mid, h, k, ref, out, extra, depth+1)
        refine(mid, right, h, k, ref, out, extra, depth+1)


def point(row, h, k, switch=False):
    e, *c = [v*(S//RAW) for v in row]
    root(c, e, h, k, switch)
    return Endpoint(e, tuple(c), k if switch else -1)


def compare_drop(node, h, claim, independent):
    k = node.crossing
    require(all(abs(x-y)+R <= S//10**17 for x, y in zip(
        (*node.c, node.e), independent["center_units"], strict=True)), "separate crossing root")
    box = [inflate(pt(v), R) for v in node.c]
    _, d1, close, _, tail, _, val = derivatives(box, node.eps(), h, k)
    _, d2, _, releases, _, alpha, _ = derivatives(box, node.eps(), h, k+1)
    drop = d1-d2
    upper, lower = close[0]*alpha[-1], (4-releases[-1])*tail[0]
    require(drop.lo > 0 and max(drop.lo, upper.lo, lower.lo) <= min(drop.hi, upper.hi, lower.hi),
            "kink identity")
    for label, x in [("epsilon", node.eps()), ("value", val), ("left", d1), ("right", d2), ("drop", drop)]:
        compare(show(x, 19), claim[label])
    return dict(k=k, eps=show(node.eps(), 19), drop=show(drop), closing_product=show(upper),
                release_product=show(lower))


QUERY = {"4/frame": (0, "0.04107829334029"), "4/edge": (0, "0.04146696354371"),
         "8/frame": (2, "0.03668889577281"), "8/edge": (1, "0.03671870675274")}


def run():
    anchors, a = read("anchors")
    summary, b = read("summary")
    raw = (HERE/"evidence.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == "f08faff2bc786d374875f73a37d2ad67814ee70a07d274abac079999261da4fa",
            "prior R055 evidence")
    own = json.loads(raw)["continuation"]
    result = {}
    require(set(anchors) == set(summary) == set(own) == set(QUERY), "groups")
    for key, ref in summary.items():
        h, m = int(key.endswith("/edge")), int(key[0])
        rows = anchors[key]["anchors"]
        path = [point(row, h, max(0, i-1), 0 < i < len(rows)-1) for i, row in enumerate(rows)]
        require(path[0].e == 0 and path[-1].e == END, "domain ends")
        switches = [compare_drop(x, h, claim, saved) for x, claim, saved in
                    zip(path[1:-1], ref["switches"], own[key]["crossings"], strict=True)]
        branches = []
        for k, (left, right, cuts, data) in enumerate(zip(path[:-1], path[1:], anchors[key]["cuts"],
                                                          ref["branches"], strict=True)):
            nodes = [left]+[point(t, h, k) for t in cuts]+[right]
            require(data["k"] == k and data["cells"] == len(nodes)-1, "branch count")
            cells, extra = [], []
            for x, y in zip(nodes, nodes[1:]):
                refine(x, y, h, k, data["lower_bounds"], cells, extra)
            branches.append(dict(k=k, cells=cells, extra=extra))
        k, lo = QUERY[key]
        e = S//4096
        require(path[k].eps().hi < e < path[k+1].eps().lo, "query branch")
        c = newton([j*S+S//4 for j in range(1, m+1)], e, h, k)
        # A separate fixed root with primal and dual conditions is sufficient globally.
        from noisy import certify
        val = certify(c, e, h, k)["value"]
        compare(val, [lo, F(lo)+F(1, 10**14)])
        result[key] = dict(events=switches, branches=branches, query_1_4096=val)
        print(key, [len(s["cells"]) for s in branches], "query", val, flush=True)
    return dict(revision=REV2, anchors_sha256=a, summary_sha256=b, evidence=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = (json.dumps(run(), indent=2, sort_keys=True)+"\n").encode("utf-8")
    out = HERE/"comparison.json"
    if args.write:
        out.write_bytes(data)
    require(out.read_bytes() == data, "comparison replay")
    print("comparison SHA-256", hashlib.sha256(data).hexdigest())
