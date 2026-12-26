"""Independent 74-digit moment equations and central differences at fixed q."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import sys
import numpy as np

CODE = Path(__file__).resolve().parents[3] / "05_算法代码"
sys.path[:0] = [str(CODE), str(CODE/"positive_splat")]
from quintic_splat import fit, reserve5, Rejected
from camera import Camera, lattice

getcontext().prec = 74
ZERO, ONE = D(0), D(1)
EPS = ONE / (2**20)
A = D(9)/16
DT = D("1e-18")
DEGREES = [(i-j, j) for i in range(6) for j in range(i+1)]


def stencil():
    # Form the inverse of the Gaussian expectation on polynomials by
    # matching mass and second/fourth pure and mixed moments.
    # A signed offset must have moments -a, 3a^2, a^2.
    diag = A*A/4
    two = (3*A*A + A)/24
    one = -A/2 - 4*two - 2*diag
    terms = {(0, 0): ONE - 4*(one+two+diag)}
    for i in (-1, 1):
        for j in (-1, 1):
            terms[i, j] = diag
        for d, w in ((i, one), (2*i, two)):
            terms[d, 0] = terms[0, d] = w
    return terms


def dot(a, b):
    return sum((s*t for s, t in zip(a, b, strict=True)), ZERO)


def build(p, dp, q, h, dt):
    # Treat passed binary inputs as exact. Linear motion is enough for a JVP.
    def coord(x, dx, xq):
        return (D(float(x)) + dt*D(float(dx)) - D(float(xq))) / D(float(h))
    basis, prior = {}, {}
    for row, col in np.ndindex(p.shape[:2]):
        x, y = (coord(p[row, col, k], dp[row, col, k], q[k]) for k in range(2))
        s = x*x + y*y
        if s < 36:
            prior[row, col] = (-s/(2*A)).exp() * (1-s/36)**4
        xp = [ONE] + [x**i for i in range(1, 6)]
        yp = [ONE] + [y**i for i in range(1, 6)]
        basis[row, col] = [xp[i]*yp[j] for i, j in DEGREES]
    coeff = stencil()
    rows = []
    for y, x in prior:
        nei = [basis[y+j, x+i] for (j, i) in coeff]
        rows.append([dot(col, coeff.values()) for col in zip(*nei)])
    total = sum(prior.values())
    return list(prior), [r/total for r in prior.values()], rows


def linear(matrix, rhs):
    # Symmetric positive definite Gram matrix. Direct high-precision elimination.
    n = len(rhs)
    m = [row + [b] for row, b in zip(matrix, rhs, strict=True)]
    for k in range(n):
        assert m[k][k] > 0
        for i in range(k+1, n):
            r = m[i][k] / m[k][k]
            for j in range(k+1, n+1):
                m[i][j] -= r*m[k][j]
    out = [ZERO]*n
    for k in reversed(range(n)):
        out[k] = (m[k][n] - dot(m[k][k+1:n], out[k+1:n])) / m[k][k]
    return out


def solve(data, fraction, start=None):
    index, prior, M = data
    cols = list(zip(*M))
    target = [ONE] + [-fraction * dot(c, prior)/(1-fraction) for c in cols[1:]]
    theta = [ZERO]*len(target) if start is None else start

    def distribution(x):
        return [r * dot(row, x).exp() for row, r in zip(M, prior, strict=True)]

    for it in range(60):
        v = distribution(theta)
        g = [dot(c, v)-a for c, a in zip(cols, target, strict=True)]
        if max(map(abs, g)) < D("1e-60"):
            break
        gram = [[ZERO] * len(cols) for _ in cols]
        for j, col in enumerate(cols):
            z = [p*y for p, y in zip(col, v, strict=True)]
            for k in range(j+1):
                gram[k][j] = gram[j][k] = dot(cols[k], z)
        step = linear(gram, g)
        gain = dot(step, g)
        objective = sum(v) - dot(target, theta)
        # Well below the quadratic convergence threshold take a full step.
        for backtrack in range(60):
            scale = ONE / (2**backtrack)
            trial = [x - scale*d for x, d in zip(theta, step, strict=True)]
            if (gain < D("1e-30") or
                (max(dot(row, trial) for row in M) < 100 and
                 sum(distribution(trial))-dot(target, trial) < objective-scale*gain/5)):
                theta = trial
                break
        else:
            raise ArithmeticError("line search")
    else:
        raise ArithmeticError("no convergence")
    w = [fraction*r + (1-fraction)*x for r, x in zip(prior, v, strict=True)]
    return w, v, theta, it


def residual(data, weights):
    return max(abs(dot(col, weights) - int(i == 0)) for i, col in enumerate(zip(*data[2])))


def audit(name, p, dp, q, h):
    args = p, dp, q, h
    center, minus, plus = [build(*args, dt) for dt in (ZERO, -DT, DT)]
    assert center[0] == minus[0] == plus[0]
    print(name, "active", len(center[0]))
    original = None
    for fraction, algorithm in ((ZERO, fit), (EPS, reserve5)):
        w, v, theta, it = solve(center, fraction)
        left = solve(minus, fraction, theta)[0]
        right = solve(plus, fraction, theta)[0]
        dw = [(r-l)/(2*DT) for l, r in zip(left, right, strict=True)]
        r = residual(center, w)
        assert r < D("1e-58")
        # Exact threshold for rounding a strictly positive real to zero in FP64.
        nzero = sum(t < D(2)**-1075 for t in v)
        print("fraction", fraction, "steps", it, "res", f"{r:.5E}", "min v/w",
              f"{min(v):.10E}", f"{min(w):.10E}", "v under half-subnormal", nzero)
        if original is None:
            original = w
        else:
            print("max original-reserve displacement", f"{max(abs(x-y) for x,y in zip(w,original)):.10E}")
        try:
            actual = algorithm(*args)
        except Rejected as exc:
            print("public rejection", str(exc))
            assert name == "curved" and not fraction
            continue
        assert list(zip(*actual.index)) == center[0]
        fw, fd = [[D(float(z)) for z in a] for a in (actual.w, actual.dw)]
        e = max(abs(t-u) for t,u in zip(w,fw))
        de = D(h)*max(abs(t-u) for t,u in zip(dw,fd))
        print("public exact-input residual, max weight/h*dweight difference",
              f"{residual(center,fw):.8E}", f"{e:.8E}", f"{de:.8E}",
              "cond", f"{actual.diagnostics['condition']:.9g}")
        assert max(e,de) < D("1e-8")


def main():
    h = .5
    g = lattice(h)
    p, dp = Camera(1, 2, 0).project(g)[:2]
    audit("curved", p, dp, np.zeros(2), h)
    p = g * [.75, 1.]
    dp = np.broadcast_to([-.8, 0.], g.shape)
    audit("inclined", p, dp, h*np.array([.75*3/8, 1/7]), h)


if __name__ == "__main__":
    main()
