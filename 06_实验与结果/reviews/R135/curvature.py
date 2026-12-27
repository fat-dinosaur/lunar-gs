"""R135 exact certificate for the horizontal curvature restriction."""
from pathlib import Path
import json
import sys
from math import lcm, isqrt
from fractions import Fraction as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_check import np, need, S, N, values, pack

M = N-2
FILE = Path(__file__).with_name("curvature.json")
DEN = 1 << 44
SCALE = 10**10


def covariance():
    """Return integer numerators of the two 63 by 63 marginals and difference."""
    I = np.eye(N, dtype=object)
    H = sum(a*np.roll(I, i-2, axis=1) for i, a in enumerate([1, 6, 16, 6, 1]))
    J = I[2:]-2*I[1:-1]+I[:-2]
    U = J@H
    V = U@H
    a = S*S/(330*M)
    b = S*S*F(9, 4)/(201670*M)
    den = lcm(a.denominator, b.denominator)
    c0, c1 = (U@U.T)*int(a*den), (V@V.T)*int(b*den)
    return c0, c1, c1-c0, den


def inertia(matrix):
    """Signs of successive leading-minor ratios by exact symmetric elimination."""
    k = matrix.copy()
    n = len(k)
    prev = 1
    negative = 0
    for i in range(n):
        a = k[i, i]
        need(type(a) is int and a != 0, "zero pivot or noninteger")
        if a*prev < 0:
            negative += 1
        if i+1 < n:
            v = k[i+1:, i]
            nxt = a*k[i+1:, i+1:]-np.outer(v, v)
            need(not np.any(nxt % prev), "Bareiss divisibility")
            k[i+1:, i+1:] = nxt//prev
        prev = a
    return negative


def propose(A, den):
    w, v = np.linalg.eigh(np.asarray(A, dtype=float)/den)
    return {"den": DEN, "eval": [round(float(x)*DEN) for x in w],
            "columns": [[round(float(x)*DEN) for x in col] for col in v.T]}


def bracket(x):
    return [x*SCALE//1, -((-x)*SCALE//1)]


def sqrt_cut(x):
    q = isqrt((x*SCALE**2)//1)
    return q, q+1


def certify(archive):
    C0, C1, A, den = covariance()
    a, b, _ = values()
    need(F(C0.trace(), den) == a["K"] and F(C1.trace(), den) == b["K"], "K traces")
    k = inertia(A)
    need(0 < k < M, "both signs")
    cols = archive["columns"]
    d = archive["eval"]
    need(archive["den"] == DEN and len(cols) == M and len(d) == M and
         all(len(col) == M and all(type(x) is int for x in col) for col in cols)
         and all(type(x) is int for x in d) and d == sorted(d) and
         d[k-1] < 0 < d[k], "candidate")
    V = np.array(cols, dtype=object).T
    B = V[:, :k]
    # Z/Q is a rational PSD contraction, even when V is not orthogonal.
    Q = int(np.max(abs(B.T@B).sum(axis=1)))
    need(Q > 0, "zero filter")
    Z = B@B.T
    lower = -F(int((A*Z).sum()), den*Q)
    # Evaluate the variational maximum using a low-rank decomposition and a
    # rigorous entrywise remainder. No eigenvector accuracy assumption.
    residual = A*DEN**3-den*((V*np.array(d, dtype=object))@V.T)
    eps = F(int(abs(residual).sum()), den*DEN**3)
    upper = F(sum((-d[i])*int((V[:, i]**2).sum()) for i in range(k)), DEN**3)+eps
    delta = a["K"]-b["K"]
    need(0 < delta < lower <= upper and upper-lower < F(1, 10**10), "certificate")
    tau = b["W"]-a["W"]
    lam = tau/lower
    top = a["W"]+lam*F(int((C0*Z).sum()), den*Q)
    need(top == b["W"]+lam*F(int((C1*Z).sum()), den*Q), "exact noise balance")
    h4 = F(3, 2)**4
    rel = 1+28*F(N, M)*lam
    return dict(marginal_negative=k, marginal_positive=M-k, Z_den=Q,
                s_minus_lower=pack(lower), s_minus_upper=pack(upper),
                error_l1=pack(eps), s_minus_x1e10=[bracket(lower)[0], bracket(upper)[1]],
                curvature_m_inv_x1e10=[sqrt_cut(lower/h4)[0], sqrt_cut(upper/h4)[1]],
                exact_filter_weight=pack(lam), exact_filter_noise_m2=pack(top),
                comparison_to_W=pack(rel), bias_ratio_upper=pack(upper/lower))


if __name__ == "__main__":
    if sys.argv[1:] == ["--create"]:
        _, _, A, den = covariance()
        data = propose(A, den)
        data["certificate"] = certify(data)
        with FILE.open("x", encoding="ascii", newline="\n") as f:
            print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f)
    else:
        need(not sys.argv[1:], "curvature.py [--create]")
        data = json.loads(FILE.read_bytes())
        need(certify(data) == data["certificate"], "mismatch")
    for key, val in data["certificate"].items():
        print(key, val["display"] if type(val) is dict else val)
