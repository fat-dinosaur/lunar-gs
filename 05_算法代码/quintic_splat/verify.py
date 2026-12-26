"""Read-only verification, with optional full forward re-evaluation."""
from inputs import np, qs, cam, BASE, HERE
import argparse
import itertools
import json
import math

import certify
import checks
import reserved
import revision
import study


def check_close(actual, ref, path=""):
    if isinstance(ref, dict):
        if actual.keys() != ref.keys():
            raise ValueError("record keys "+path)
        for key in ref:
            check_close(actual[key], ref[key], path+"/"+key)
    elif isinstance(ref, list):
        if len(actual) != len(ref):
            raise ValueError("record size "+path)
        for j, (x, y) in enumerate(zip(actual, ref)):
            check_close(x, y, path+"/"+str(j))
    elif isinstance(ref, float):
        if not math.isclose(actual, ref, rel_tol=1.e-7, abs_tol=3.e-14):
            raise ValueError((path, actual, ref))
    elif actual != ref:
        raise ValueError((path, actual, ref))


def read(name):
    data = json.loads((HERE/name).read_text(encoding="utf-8"))
    for key, expected in data["sha256_lf"].items():
        path = (BASE if key in ("moment.py", "camera.py", "grid.md") else HERE)/key
        if study.digest(path) != expected:
            raise ValueError("source digest mismatch "+key)
    return data


def wrong_signs():
    h = .5
    x = cam.lattice(h)
    c = cam.material(x)[0]
    out = []
    for s, a, v in itertools.product(range(3), repeat=3):
        model = cam.Camera(s, a, v)
        P, dP = model.project(x)[:2]
        for p, phase in enumerate(cam.PHASE):
            q, _, ref = study.truth(model, h*np.array(phase), h)
            total = np.zeros(2)
            for j, (offset, w) in enumerate(cam.area_nodes(h)):
                r = q+offset
                truth = ref[1] if j == 4 else model.truth(r, h)[2][1]
                pred = reserved.fit(P, dP, r, h).apply(c)[1]
                total += w*np.array([truth, pred])
                if j == 4 and abs(truth) > 1.e-10 and truth*pred < 0:
                    out.append(["center", s, a, v, p, truth, pred])
            if abs(total[0]) > 1.e-10 and total[0]*total[1] < 0:
                out.append(["area", s, a, v, p, *total])
    return out


def extra():
    # Oscillatory weights along an exact null direction of all 21 constraints.
    ix, p, dp = qs.axis(.25)
    vec = np.array([1., -6., 15., -20., 15., -6., 1., 0.])
    for d in range(7):
        if vec@ix**d != (720 if d == 6 else 0):
            raise ValueError("sixth difference")
    if min(p-1.e-6*abs(vec)) <= 0:
        raise ValueError("positivity")
    # Constant reproduction and implicit JVP in the reserve method on a
    # sheared affine map with an offset, a moving Jacobian and fixed q.
    h = .125
    x = cam.lattice(h)
    X = h*np.array([.31, -.14])
    A = np.array([[.73, -.14], [.17, .88]])
    B = np.array([[-.25, .22], [.19, .09]])
    b, db = np.array([2., 3.]), np.array([.5, -.27])
    P, dP, q = x@A.T+b, x@B.T+db, X@A.T+b
    k = reserved.fit(P, dP, q, h)
    checks.close(k.apply(np.ones(x.shape[:2])), [1., 0.], 0.)
    dX = -np.linalg.solve(A, X@B.T+db)
    for i in range(2):
        checks.close(k.apply(x[..., i]), [X[i], dX[i]], 1.e-11)
    # Opposite perturbation should reverse the tangent, not affect weights.
    rev = reserved.fit(P, -dP, q, h)
    checks.close(k.w, rev.w, 1.e-14)
    checks.close(k.dw, -rev.dw, 1.e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    base, new = read("grid.json"), read("revision.json")
    extra()
    if args.full:
        check_close(study.run(), base)
        check_close(revision.run(), new)
    else:
        check_close(checks.run(), base["tests"])
        check_close(revision.fd(), new["tests"])
        evidence = certify.run()
        check_close(evidence, new["evidence"])
    if any("failure" in r for r in new["evidence"]) or len(new["evidence"]) != 70:
        raise ValueError("interior evidence")
    if len(new["tests"]) != 15 or max(t["absolute"] for t in new["tests"]) >= 1.e-6:
        raise ValueError("finite difference")
    for group in ("center", "area"):
        for result in (base, new):
            rows = result["grid"]["table"]
            for row in rows:
                if row["group"] == group and row["method"] == "reserve5":
                    d = row["diagnostics"]
                    if (row["failures"] or d["min_weight"] <= 0 or d["residual"] > 1.e-12
                            or d["tangent"] > 1.e-8 or d["condition"] >= 1.e14):
                        raise ValueError("reserve check")
        before, after = [z["grid"]["rates"][group+"/"+m] for z, m in
                         ((base, "entropy5"), (new, "reserve5"))]
        if before["failures"] != 24 or before["order_gate"] or not after["order_gate"]:
            raise ValueError("decision")
        for key in ("value", "jvp"):
            def final(z, method):
                return next(r[key]["rmse"] for r in z["grid"]["table"] if
                            r["method"] == method and r["group"] == group and r["exponent"] == 5)
            if final(new, "reserve5") >= final(base, "positive3"):
                raise ValueError("final comparison")
    wrong = wrong_signs()
    if [sum(r[0] == g for r in wrong) for g in ("center", "area")] != [2, 5]:
        raise ValueError("wrong sign count")
    for row in wrong:
        print(*row)
    print("verified", "full" if args.full else "core", "QS01 + QS01b")


if __name__ == "__main__":
    main()
