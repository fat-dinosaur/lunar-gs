"""Independent box checks, score derivatives, reversal, bounds, dense comparison."""
import study as S
from study import (np, math, json, argparse, METHODS, pair, predict, diagnose,
                   _models as M, _solve as F, HERE, output)

GX, GW = np.polynomial.legendre.leggauss(32)


def independent_kernel(u, gaussian):
    if gaussian:
        return np.exp(-.5*(u/.75)**2)
    def B(x):
        return (np.maximum(0., 2-abs(x))**3-4*np.maximum(0., 1-abs(x))**3)/6
    return (74*B(u)+11*B(u-1.)+11*B(u+1.))/96.


def continuous(n, t, gaussian):
    """Split the actual unit box at the nearest integer spline knot."""
    x = np.arange(n)
    r = x[:, None]-x[None, :]
    def value(u):
        a = independent_kernel(r+u, gaussian)
        return a/a.sum(axis=-1, keepdims=True)
    total = np.zeros_like(r, dtype=float)
    for a, b in ((t-.5, 0.), (0., t+.5)):
        u = ((GX+1)*(b-a)*.5+a)[:, None, None]
        total += .5*(b-a)*np.einsum("i,ijk->jk", GW, value(u))
    return total, value(t+.5)-value(t-.5)


def mass(n, t):
    """Independent integral-before-normalization check by Gaussian CDF."""
    i = np.arange(n)
    z = i[:, None]+t-i[None, :]
    cdf = np.vectorize(lambda v: .5*math.erfc(-v/(.75*math.sqrt(2))))
    pdf = lambda v: np.exp(-.5*(v/.75)**2)/(.75*math.sqrt(2*math.pi))
    v = cdf(z+.5)-cdf(z-.5)
    dv = pdf(z+.5)-pdf(z-.5)
    norm = v.sum(axis=-1, keepdims=True)
    return v/norm, (dv-v/norm*dv.sum(axis=-1, keepdims=True))/norm


def evaluate(W, D, s):
    j = min(M.COUNT-1, int((s+.5)*M.COUNT))
    u = (s-M.KNOTS[j])*M.COUNT
    a, b = W[j], W[j+1]
    c, d = D[j], D[j+1]
    v = (1-u)**2*((1+2*u)*a+u*M.STEP*c)+u**2*((3-2*u)*b+(u-1)*M.STEP*d)
    dv = (6*u*(1-u)*(b-a)*M.COUNT+(1-u)*(1-3*u)*c+u*(3*u-2)*d)
    return v, dv


def box_tests(n):
    W, D, wt, cond, failed = M.tables(n)
    if failed:
        raise ArithmeticError(failed)
    delta = {}
    for name in ("gs_box", "bspline_box", "gs_fit", "bspline_fit", "gs_mass"):
        j = METHODS.index(name)-1
        gaussian = name.startswith("gs")
        B = continuous(n, 0., gaussian)[0]
        row = {}
        for key, phases in (("knots", (-.5, -.3125, 0., .125, .5)),
                            ("inside", (-.4963, -.218, -.0027, .048, .3317, .494))):
            errors = []
            for t in phases:
                actual = evaluate(W[j], D[j], t)
                truth = mass(n, t) if name == "gs_mass" else continuous(n, t, gaussian)
                if name.endswith("_fit"):
                    truth = tuple(np.linalg.solve(B.T, T.T).T for T in truth)
                errors.append([float(np.max(abs(v-y[1:-1]))) for v, y in zip(actual, truth)])
            row[key] = np.max(errors, axis=0).tolist()
        if max(row["knots"]) > 1.e-10:
            raise ArithmeticError(("box integration", name, row))
        delta[name] = row
    zero = M.COUNT//2
    for name in ("lagrange6", "spline", "gs_fit", "bspline_fit"):
        j = METHODS.index(name)-1
        np.testing.assert_allclose(W[j, zero], np.eye(n)[1:-1], atol=2.e-13, rtol=0.)
    # Lagrange reproduction at knots up to degree 6; natural spline is exact on linear data.
    for degree in range(7):
        x = np.linspace(-1., 1., n)
        y = x[1:-1]+M.KNOTS[:, None]*(2/(n-1))
        for j in ([0, 1] if degree < 2 else [0]):
            np.testing.assert_allclose(W[j]@x**degree, y**degree, atol=1.e-13, rtol=0.)
            dy = degree*y**max(0, degree-1)*2/(n-1)
            np.testing.assert_allclose(D[j]@x**degree, dy, atol=1.e-13, rtol=0.)
    return dict(condition=cond, quadrature=delta,
                partition=float(np.max(abs(W.sum(axis=-1)-1.))),
                derivative_sum=float(np.max(abs(D.sum(axis=-1)))))


def dense(P):
    # 64 subintervals of each Hermite interval, including every endpoint.
    best = [math.inf]*len(P)
    for i, piece in enumerate(P):
        t = np.linspace(0., 1., 65)[:, None, None]
        a, b, c, d = piece.transpose(1, 0, 2)
        r = ((d*t+c)*t+b)*t+a
        best[i] = float(np.min(np.sum(r*r, axis=-1)))
    return best


def score_tests(m):
    W, D, wt, _, _ = M.tables(2*m+1)
    worst = np.zeros((len(METHODS), 3))
    nonmin = []
    for name, step, noise in (("mixed", .27, .005), ("fast", -.5, 1/4096),
                              ("edge", -.08, .005), ("stripe", .08, 0.),
                              ("nyquist", .27, 0.), ("alias_high", -1/3, 0.)):
        a, b = pair(name, m, step, noise)
        info = diagnose(a, b, noise)
        y, z = F.observations(a, b, noise)
        P, power, active, values = F.curves(y, z, W, D, wt)
        grid = dense(P)
        g = .25*(y[2:]-y[:-2]+z[2:]-z[:-2])
        d = z[1:-1]-y[1:-1]

        def independent(s):
            f = np.array([evaluate(w, v, s)[0]@y-z[1:-1] for w, v in zip(W, D)])
            r = np.array([evaluate(w, v, -s)[0]@z-y[1:-1] for w, v in zip(W, D)])
            return np.r_[wt@(d-s*g)**2, .5*((f*f+r*r)@wt)]

        def analytic(s):
            return np.array([[wt@(d-s*g)**2, 2*wt@(g*(s*g-d)), 2*wt@(g*g)]]
                            +[list(F.score(p, s)) for p in P])
        for t in (-.49997, -.231, -.03125, .0, .0943, .367, .4999):
            e = 1.e-6
            val = independent(t)
            fd = (independent(t+e)-independent(t-e))/(2*e)
            data = analytic(t)
            q = ((t+.5)*M.COUNT) % 1.
            derivative = sum(k*q**j for j, k in enumerate(power[:, int((t+.5)*M.COUNT)].T))*M.COUNT
            stats = np.stack([abs(data[:, 0]-val), abs(data[:, 1]-fd),
                              np.r_[0., abs(data[1:, 1]-derivative)]], axis=-1)
            worst = np.maximum(worst, stats)
        for i, method in enumerate(METHODS[1:]):
            row = info[method]
            if row["status"] == "ok":
                nonmin.append(row["loss"]-grid[i])
    if max(worst[:, 1]) >= 1.e-6 or max(nonmin) > 1.e-11:
        raise ArithmeticError("objective or search")
    return dict(by_method=dict(zip(METHODS, worst.tolist())), checked=len(nonmin),
                worst_excess=max(nonmin))


def inputs():
    x = np.arange(-4., 5.)
    y, z = .5+.07*x, .5+.07*(x+.27)
    linear = predict(y, z, 0.)
    for name in ("direct", "spline", "lagrange6"):
        np.testing.assert_allclose(linear[name], .27, atol=1.e-12, rtol=0.)
    if max(abs(p) for p in predict(.0*x, .0*x, 0.).values()) != 0.:
        raise ArithmeticError("constant")
    if any(abs(p) > .5 for p in predict(y, y+.4, .1).values()):
        raise ArithmeticError("bound")
    bad = [(x, x[:-1], 0.), (x[:6], x[:6], 0.), (x, x, -1.), (x, x, math.nan),
           (x, x, np.array([.1])), (x, x+np.inf, 0.), (x, x.astype(complex), 0.)]
    for args in bad:
        try:
            predict(*args)
        except ValueError:
            continue
        raise ArithmeticError("accepted malformed input")
    return linear


def window_probe():
    """Post hoc, fixed central seven sites of a formal unit-slope test."""
    result = {}
    for m in (4, 8, 12):
        x = np.arange(-m, m+1)
        result[str(m)] = {}
        for name, g in (("gaussian", True), ("bspline", False)):
            y = continuous(len(x), .27, g)[0]@x
            error = (y-x-.27)[m-3:m+4]
            result[str(m)][name] = float(max(abs(error)))
    return result


def run():
    result = {"linear": inputs(), "window_probe": window_probe()}
    for m in (4, 8):
        result[str(m)] = dict(box=box_tests(2*m+1), score=score_tests(m))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--full", action="store_true", help="repeat all registered pairs")
    args = parser.parse_args()
    checks = run()
    if args.save:
        output("checks.json", checks)
    if args.full:
        old = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
        res = S.run()
        for x, y in zip(old["cases"], res["cases"], strict=True):
            if x[:4] != y[:4]:
                raise ArithmeticError("input mismatch")
            np.testing.assert_allclose(x[4:], y[4:], atol=1.e-10, rtol=0.)
        if max(res["symmetry"]) >= 1.e-9:
            raise ArithmeticError("swap or reflection")
        print("reproduced", len(res["cases"]), "inputs")
    for m in ("4", "8"):
        print(m, checks[m]["score"], checks[m]["box"]["quadrature"])
