"""Exact post-check for the strict feasibility of the ORIGINAL failed supports."""
from inputs import np, qs, cam, HERE, ERRORS
import json
import reserved


def dyadic(data):
    """Integer array and common exact denominator, without int64 arithmetic."""
    ratios = [float(z).as_integer_ratio() for z in data.flat]
    D = max(b for a, b in ratios)
    nums = [a*(D//b) for a, b in ratios]
    return np.array(nums, dtype=object).reshape(data.shape), D


def exact_matrix(P, q, h, index):
    # Inputs interpreted as exact binary rationals. This path does not use
    # floating z, polynomial powers or stencil coefficients.
    if h != .5:
        raise ValueError("certificate grid")
    Z, d = dyadic(np.vstack([P.reshape(-1, 2), q]))
    x, y = (2*(Z[:-1]-Z[-1])).reshape(P.shape).transpose(2, 0, 1)
    active = np.nonzero(x*x+y*y < 36*d*d)
    if not all(np.array_equal(i, j) for i, j in zip(index, active)):
        raise ArithmeticError("rounded support differs")
    j, i = index
    sites = [(0, 0, 6548)]
    for r, coeff in ((1, -1416), (2, 129)):
        sites.extend([(0, r, coeff), (0, -r, coeff), (r, 0, coeff), (-r, 0, coeff)])
    sites.extend((dx, dy, 162) for dx in (-1, 1) for dy in (-1, 1))
    D = 2048*d**5
    terms = []
    for deg in range(6):
        for k in range(deg+1):
            v = x**(deg-k)*y**k
            nums = sum(c*v[j+dy, i+dx] for dx, dy, c in sites)
            terms.append(nums*d**(5-deg))
    M = np.column_stack(terms)
    if not (M[:, 0] == D).all():
        raise ArithmeticError("incorrect constant")
    return M, D


def norm(a):
    return max(sum(abs(n) for n in row) for row in a)


def prove(P, q, h, k, F):
    M, DM = exact_matrix(P, q, h, k.index)
    W, DW = dyadic(k.w)
    if min(W) <= 0:
        raise ArithmeticError("not positive")
    A = np.column_stack([np.ones(len(F)), F])
    Y, DY = dyadic(np.linalg.solve((A.T*k.w)@A, A.T).T)
    # W, M, Y, identity and all subsequent arithmetic are Python integers.
    H = M.T*W
    D = DM*DW*DY
    delta = np.eye(21, dtype=object)*D-H@Y
    b = -(M.T@W)
    b[0] += DM*DW
    contraction = norm(delta)
    scaled_error = norm(Y)*max(abs(b))
    if contraction >= D or scaled_error >= D-contraction:
        raise ArithmeticError("interior not certified")
    # Only presentation quantities are rounded, after the integer comparisons.
    return dict(defect=contraction/D, correction=scaled_error/(D-contraction),
                lower=(min(W)*(D-contraction-scaled_error))/(DW*(D-contraction)))


def rejected_geometries():
    baseline = json.loads((HERE/"grid.json").read_text(encoding="utf-8"))
    reasons = baseline["failures"]["entropy5"]
    if list(reasons) != ["nonpositive or nonfinite weight"]:
        raise ValueError("unrecognized original results")
    for key, masks in next(iter(reasons.values())).items():
        e, s, a, p = map(int, key.split("."))
        if (e, s, a) != (1, 1, 2) or len(set(masks)) != 1:
            raise ValueError("unexpected original rejection")
        for j in range(9):
            if masks[0] & (1 << j):
                yield s, a, p, j


def run():
    h = .5
    x = cam.lattice(h)
    area = tuple(cam.area_nodes(h))
    out = []
    for s, a, p, node in rejected_geometries():
        model = cam.Camera(s, a, 0)
        q = model.project(h*np.array(cam.PHASE[p]))[0]+area[node][0]
        P, dP = model.project(x)[:2]
        info = dict(phase=p, node=node)
        try:
            idx, l, dl, F, dF, *_ = reserved.design(P, dP, q, h)
            zeros = []
            for v in range(3):
                # Cross-check that all three original variations share one geometry.
                p2, d2 = cam.Camera(s, a, v).project(x)[:2]
                np.testing.assert_array_equal(p2, P)
                _, l2, dl2, F2, dF2, *_ = reserved.design(p2, d2, q, h)
                w, dw, H, _ = qs.entropy(l2, dl2, F2, dF2)
                if not np.isfinite(dw).all() or not np.isfinite(w).all() or min(w) != 0.:
                    raise ArithmeticError("not an exponent underflow case")
                zeros.append(int(np.sum(w == 0)))
            info["zero_counts"] = zeros
            k = reserved.fit(P, dP, q, h)
            np.testing.assert_array_equal(idx, k.index)
            info.update(prove(P, q, h, k, F))
        except ERRORS+(ArithmeticError,) as exc:
            info.update(failure=str(exc))
        out.append(info)
    if len(out) != 70:
        raise ValueError("incomplete failures")
    return out


if __name__ == "__main__":
    rows = run()
    print(len(rows), "certificates", sum("failure" not in r for r in rows))
    print(rows[:2], [r for r in rows if "failure" in r][:3])
