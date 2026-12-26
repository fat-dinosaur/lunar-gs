"""A same-material necessary inequality at two horizontal transitions of 0341."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import (C, DISK, F, Q, np, must, ledger, generate, blind, json, check, solve,
                   ticks, sha, obj, as_csv)
from model import Set, orient, endpoints
from witness import live, registered, projection, replace, shape
from paired_relief import _components
from paired_relief.sensor import observe
from shape_evidence.support import templates

U = 256


def box(codes):
    # 8*code = left + 6*middle + right, up to +/-8, in [0,4096].
    # Simultaneous outward Jacobi rounds. Exterior boxes are always free.
    scale = 1 << 24
    top = scale*4096
    c = codes.astype(np.int64)*8*scale
    low, high = c*0, c*0+top
    for _ in range(32):
        def two(array, fill):
            a = np.pad(array, ((0, 0), (0, 0), (1, 1)), constant_values=fill)
            return a[:, :, :-2]+a[:, :, 2:]
        low, high = (np.maximum(low, (c-8*scale-two(high, top))//6),
                     np.minimum(high, -((two(low, 0)-c-8*scale)//6)))
    must(low <= high, "no box")
    return low, high, top


def edge(z, b, j, r, boxes):
    """A15 darkness vs B16 brightness, in absolute projected coordinates."""
    a, c = z+b.a[j], z+b.c[j]
    l, h = 33*r+14, 33*r+17
    # P,Q both increasing. Both inverse boxes must lie in (14,17).
    must(14*512-a[l]+32 < 29*256 and 14*512+c[l]+32 < 31*256 and
         17*512-c[h]-32 > 31*256 and 17*512+a[h]-32 > 33*256, "crop")
    # d = -(right-left) in ticks here. Bound Q-P on the crop by linear interpolation.
    sep = F(int(c[l:h+1].max()-b.delta[j, 0]), U)
    count = 1 if sep <= 2 else 2
    must(sep <= count+1, "extra boxes")
    low, high, full = boxes
    alpha = F(int(full-high[0, r, 15]), full) - F(9, 7)*F(
        int((full-low[1, r, 17:17+count]).sum()), full)
    beta = F(int(low[1, r, 16]), full) - F(9, 7)*F(int(high[0, r, 15-count:15].sum()), full)
    xi = (1+alpha-beta)/2
    cap = F(17, 8)-alpha-beta
    must(0 < alpha < 1 and 0 < beta < 1 and 0 < xi < 1 and cap >= F(11, 8), "event bounds")
    fcap = cap*U-(1-xi)*int(z[l+1])-xi*int(z[l+2])
    return dict(row=r, neighbors=count, max_sep_m=sep, alpha=alpha, beta=beta, xi=xi,
                height_m=cap, residual_256=fcap)


def path(i, k, center):
    """Cost of one horizontal-then-vertical soft path. No D4 shortcut required."""
    def axis(u, v, origin):
        near, far = sorted((u, v))
        inward = max(0, min(far, origin)-near)
        outward = far-near-inward
        return 56*inward+16*outward if u <= v else 16*inward+56*outward
    x, y = center
    return axis(i%33, k%33, x)+axis(i//33, k//33, y)


def weighted(w, n, m, x):
    # Maximum of n*f15 + m*f16 under the single oblique bound and signed slope.
    coef = m-(m+n)*w["xi"]
    dl, dh = (-56, 16) if x == 15 else (-16, 56)
    return (n+m)*w["residual_256"]+max(dl*coef, dh*coef)


def assign(disk, c, cuts, center):
    """Pick one valid route for each disk node. State counts L14,R14,L15,R15."""
    start = [33*r+x for r in (14, 15) for x in (15, 16)]
    dp = {(0, 0, 0, 0): (0, "")}
    for j in disk.tolist():
        fee = [path(i, j, center) for i in start]+[int(c[j])]
        best = {}
        for state, (cost, seq) in dp.items():
            for i, f in enumerate(fee):
                counts = list(state)
                if i < 4:
                    counts[i] += 1
                t = tuple(counts)
                pair = cost+f, seq+"abcdC"[i]
                if t not in best or pair < best[t]:
                    best[t] = pair
        dp = best
    return min((fee+weighted(cuts[0], a, b, center[0])+weighted(cuts[1], d, e, center[0]),
                seq, fee, (a, b, d, e)) for (a, b, d, e), (fee, seq) in dp.items())


def templates_in(b, j, maskcap, action):
    k = b.k[j]
    x, y = C[k]
    data, _, _, sums = templates()
    table = data[18-y:51-y, 18-x:51-x].reshape(1089, -1)
    # Only pointwise extrema are used. This remains a superset of registered worlds.
    mask = (table >= ((b.a[j]+3)//4)[:, None]).all(0) & (table <= (b.c[j]//4)[:, None]).all(0)
    if mask.any():
        lim = 4*int(sums[mask].max())
        maskcap.append(F(int(action[DISK[k]].sum()), lim))
        return int(mask.sum()), lim
    return 0, 0


def branch_report(codes, run):
    sets, moves, scores, proof = run
    z, _, _, _, (_, lo, hi, _) = proof
    b, g, action = sets["shift"], sets["holes"], moves["shift"]
    must((b.sign == 1).all() and len(b.k) == 6, "0341 branches")
    p, q = endpoints(*orient(b.sign, lo, hi), b.k)
    boxes = box(codes)
    grid, safe, template, known = [], [], [], []
    stats, cuts = [], []
    for j, k in enumerate(b.k):
        x, y = C[k]
        disk = DISK[k]
        n, cap = int(action[disk].sum()), int(b.c[j, disk].sum())
        # Simultaneous maximum attained in S. No camera or hole feasibility implied.
        i = g.index(1, k)
        r = b.delta[j, 1]
        field = b.c[j]
        shape(field, k)
        must((g.a[i] <= field) & (field <= g.c[i]) & (p[j] <= field-r) & (field-r <= q[j]), "S")
        one = Set(*(a[j:j+1] for a in (b.sign, b.k, b.a, b.c, b.lower, b.upper, b.delta)))
        opt = int(solve(z, one)[disk].sum())
        known.append(F(opt, cap))
        template_count, template_cap = templates_in(b, j, template, action)
        lattice = int((field[disk]//4).sum())*4
        grid.append(F(n, lattice))
        upper, assignment, fee, counts = F(cap), "C"*13, cap, (0,)*4
        if 4*n < cap:
            must(x in (15, 16), "unexpected branch")
            w = [edge(z, b, j, row, boxes) for row in (14, 15)]
            cuts.extend(dict(x=x, y=y, **rec) for rec in w)
            upper, assignment, fee, counts = assign(disk, field, w, (x, y))
        safe.append(n/upper)
        stats.append(dict(x=x, y=y, action_256=n, cap_S=cap, ratio_S=F(n, cap), cap_grid=lattice,
                          fee=fee, route=assignment, weights=" ".join(map(str, counts)), cap_PL=upper,
                          ratio_PL=n/upper, cap_templates=template_cap, retained=template_count,
                          known_opt_256=opt, known_ratio=F(opt, cap)))
    result = dict(S=min(b.ratios(action).values()), grid=min(grid), PL=min(safe),
                  template=min(template), known_center_min=min(known))
    must(result["S"] == scores["shift"] <= result["grid"] < Q <= result["PL"], "claim")
    return stats, cuts, result


def case():
    seed, ids = ledger()
    w = generate(seed, 28)[3]
    raw, *run = blind(w["codes"], w["initial_m"])
    must(ids[28, w["level"]] == "0341" and sha(raw) == obj("prediction")["predictions"]["0341"],
         "wrong observation")
    return seed, w, run


def verify_edits(seed, w, run, result):
    edit = json.loads((Path(__file__).parent/"edits.json").read_bytes())
    plane, relief, mats, shifts, noise, meta = _components(seed, 28)
    orig = plane+relief
    terrain = orig.copy()
    terrain[:, 8:41] = replace(orig[:, 8:41], edit["h64"])
    mat = replace(mats[1], edit["light"])
    eps = replace(noise, edit["noise"])
    for field, light, errors in ((orig, mats[1], noise), (terrain, mat, eps)):
        codes, boxes = projection(field, light, errors, shifts)
        ref, ref_boxes = observe(field, light, shifts, errors)
        must((codes == ref) & (codes == w["codes"]), "same codes")
        must(boxes == ref_boxes, "exact integrals")
    _, moves, _, proof = run
    k = C.index(tuple(meta["center_xy"]))
    disk = DISK[k]
    f = (terrain-plane)[:, 8:41].ravel()*4
    live(proof, 1, k, f, shifts)
    must(not registered(f), "outside template family")
    allowed = (((32 <= mat) & (mat <= 160)) | ((3936 <= mat) & (mat <= 4064))) & (mat % 4 == 0)
    n = int(moves["shift"][disk].sum())
    ratio = F(n, int(f[disk].sum()))
    actual = F(n, int((ticks(w["truth_m"])-proof[0])[disk].sum()))
    must(result["PL"] <= ratio < actual, "witness")
    return dict(new_ratio=ratio, original=actual, disk_256=int(f[disk].sum()),
                changed_nodes=int((terrain != orig).sum()), changed_material=int((mat != mats[1]).sum()),
                changed_noise=int((eps != noise).sum()), outside_B=int((~allowed).sum()))


if __name__ == "__main__":
    seed, scene, run = case()
    stats, cuts, result = branch_report(scene["codes"], run)
    result["integer_PL"] = min(F(r["action_256"], int(r["cap_PL"]//4)*4) for r in stats)
    result["witness"] = verify_edits(seed, scene, run, result)
    check("branches.csv", as_csv(stats))
    check("edges.csv", as_csv(cuts))
    check("case.json", json.dumps(result, indent=2, sort_keys=True, default=str)+"\n")
    print(result)
