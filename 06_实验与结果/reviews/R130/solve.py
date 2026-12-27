"""R130 search. Quantized results must pass verify.py and exact.py separately."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import reconstruct, np, require, HERE
from exact import DEN, data_row, package
from scipy.optimize import minimize
from morph_linear.contrasts import triple
from morph_linear.local_metric import gram


def search(A, target, G, L):
    """Maximize the minimum scaled slack, using a W-orthonormal basis."""
    G = (G+G.T)/2
    scale = np.sqrt(np.maximum(np.diag(G), 1e-25))
    val, vec = np.linalg.eigh(G/scale[:, None]/scale)
    keep = val > 1e-11
    B = G[0, 0]
    P = vec[:, keep]/scale[:, None]*np.sqrt(B/val[keep])
    a, rhs, b = A@P, target, G[0]@P/B
    denom = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
    a, rhs = a/denom[:, None], rhs/denom
    base = np.zeros(len(b)+1)
    base[-1] = -1.

    def fun(z):
        p = z[:-1]
        return np.r_[a@p-rhs, b@p-p@p, p@p-L/B] - z[-1]

    def jac(z):
        p = z[:-1]
        return np.column_stack((np.vstack((a, b-2*p, 2*p)), -np.ones(len(a)+2)))

    z = np.r_[.7*b, -.1]
    fit = minimize(lambda v: -v[-1], z, jac=lambda v: base, method="SLSQP",
                   constraints={"type": "ineq", "fun": fun, "jac": jac},
                   options={"ftol": 1e-11, "maxiter": 200})
    x = P@fit.x[:-1]
    C, R = G[0]@x, x@G@x
    return x, np.array([min(A@x-target), C-R, R-L])


from functools import lru_cache
from scipy.linalg import cholesky_banded, cho_solve_banded
from guarded_detail.operators import remove
from morph_linear.local_metric import C, U


@lru_cache(None)
def factor():
    # Lower diagonals of 4225 W, plus anchors eliminating the affine kernel.
    n = len(C)
    idx = np.arange(n*n)
    t = np.zeros((4*n+5, n*n))
    t[0] = 1.
    for k in range(len(t)):
        a, b = divmod(idx[:n*n-k], n)
        i, j = divmod(idx[k:], n)
        t[k, :n*n-k] -= ((C[i,a]+U[i,a])*C[j,b]+C[i,a]*U[j,b])
    t[0, [0, n-1, n*(n-1)]] += 1
    return cholesky_banded(t, lower=True)


def lifts(q):
    rhs = remove(q.reshape(10,65,65)).reshape(10,-1).T*4225
    z = cho_solve_banded((factor(),True), rhs)
    return remove(z.T.reshape(10,65,65))


def six_dual(A, target, G):
    # A certificate valid ONLY for the six-dimensional restriction.
    G = (G+G.T)/2
    H = A@np.linalg.solve(G, A.T)
    norm = np.sqrt(np.diag(H))
    q = np.sqrt(G[0, 0])
    d = (target-.5*A[:, 0])/(q*norm)
    h = H/norm[:, None]/norm
    fit = minimize(lambda t: .25*t@h@t-d@t, np.zeros(len(d)),
                   jac=lambda t: .5*h@t-d, bounds=[(0., None)]*len(d),
                   method="SLSQP", options={"ftol": 1e-13, "maxiter": 300})
    v = np.maximum(0., fit.x)*q/norm
    return [round(float(a)*DEN) for a in v]


def propose(z, bounds, L):
    orig = triple(z[1:]).reshape(15, -1)
    target = bounds.ravel().copy()
    target[:10] += orig[:10]@z[0].ravel()
    dual = None
    for n in (6, 16):
        columns = z if n == 6 else np.concatenate((z, lifts(orig[:10])))
        G = gram(columns).reshape(n, -1)@columns.reshape(n, -1).T
        A = orig@columns.reshape(n, -1).T
        x, slack = search(A, target, G, L)
        if min(slack) > 1e-9:
            v = x if n == 6 else x@columns.reshape(n, -1)
            return dict(basis="six" if n == 6 else "pixels",
                        nums=[round(float(a)*DEN) for a in v], dual6=dual)
        if n == 6:
            dual = six_dual(A, target, G)
    raise ArithmeticError("search unresolved; no infeasibility conclusion")


def run():
    proofs, matrices = [], []
    for mat, raw, short, z, a, L, upper in reconstruct():
        key = mat["case"]
        w = dict(case=key, **propose(z, a, L))
        proofs.append(w)
        matrices.append(data_row(mat, z, upper, w))
        print(key, w["basis"], "verified input matrices", flush=True)
    require(len(proofs) == 26, "incomplete")
    return {"witness.json": dict(den=DEN, rows=proofs),
            "constraints.json": package(matrices)}


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--create"]), "solve.py [--create]")
    create = sys.argv[1:] == ["--create"]
    if create:
        require(not any((HERE/k).exists() for k in ("witness.json", "constraints.json")),
                "refuse overwrite")
    for name, obj in run().items():
        if create:
            with (HERE/name).open("x", encoding="ascii", newline="\n") as dest:
                print(json.dumps(obj, allow_nan=False, separators=(",", ":")), file=dest)
        else:
            require(obj == json.loads((HERE/name).read_bytes()), "candidate differs: "+name)
        print(name, "created" if create else "matched")
