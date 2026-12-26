"""Exact controls, independent affine polynomial checks and nonlinear JVP tests."""
from inputs import np, qs, cam, kernel, ERRORS, METHODS
from fractions import Fraction as R
from math import comb
import itertools


def exact():
    rows = [[R(c, row[0]) for c in row[1:]] for row in qs.TABLE]
    rows += [row[::-1] for row in rows[::-1]]
    a = R(9, 16)
    moments = (1, 0, a, 0, 3*a*a, 0, 15*a**3)
    for k, row in enumerate(rows):
        for p in range(6):
            actual = sum(c*j**p for j, c in enumerate(row, -3))
            expect = sum(R(comb(p, i)*comb(k, i), comb(5, i))*moments[p-i]
                         for i in range(min(k, p)+1))
            if actual != expect:
                raise ValueError("Bernstein identity")
    rho = R(qs.RHO)
    minimum = min(min(row) for row in rows)
    # Blossom at (-rho,...,-rho,0,...,0) and (1,...,1,1+rho,...).
    for left, right in ((-rho, 0), (1, 1+rho)):
        for i in range(6):
            coeff = rows
            for z in [left]*(5-i)+[right]*i:
                coeff = [[(1-z)*x+z*y for x, y in zip(u, v)] for u, v in zip(coeff, coeff[1:])]
            minimum = min(minimum, min(coeff[0]))
    if minimum <= 0:
        raise ValueError("extension not certified")
    u = R(1, 4)
    raw = [sum(c*j**6 for j, c in enumerate(row, -3)) for row in rows]

    def evaluate(p):
        return sum(comb(len(p)-1, i)*u**i*(1-u)**(len(p)-1-i)*v for i, v in enumerate(p))
    e = evaluate(raw)-sum(comb(6, i)*u**i*moments[6-i] for i in range(7))
    de = evaluate([5*(v-b) for b, v in zip(raw, raw[1:])])-sum(
        comb(6, i)*i*u**(i-1)*moments[6-i] for i in range(1, 7))
    if not (e and de):
        raise ValueError("saturation coefficient")
    return dict(bernstein_min=str(minimum), sixth=str(e), sixth_jvp=str(de))


def close(x, y, atol):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def affine():
    h = .125
    x = cam.lattice(h)
    A = np.array([[1.1, -.25], [.35, .84]])
    B = np.array([[.13, .10], [-.04, .18]])
    P, dP = x@A.T, x@B.T+np.array([.7, -.2])
    mu = [1., 0., qs.A, 0., 3*qs.A**2, 0.]
    out = {}
    for m in ("blend5", "entropy5"):
        errors = []
        for phase in (*cam.PHASE, (qs.RHO, -qs.RHO)):
            X = h*np.array(phase)
            dX = -np.linalg.solve(A, X@B.T+[.7, -.2])
            k = kernel(m, P, dP, A@X, h)
            u, v = ((x[k.index]-X)/h).T
            close(k.apply(np.ones(x.shape[:2])), [1., 0.], 0.)
            for axis in range(2):
                close(k.apply(x[..., axis]), [X[axis], dX[axis]], 5.e-12)
            for i, j in ((0, 0), *qs.POWER):
                poly = u**i*v**j
                d = i*mu[i-1]*mu[j]*dX[0]+j*mu[i]*mu[j-1]*dX[1]
                errors.append([abs(k.w@poly-mu[i]*mu[j]), abs(h*k.dw@poly-d)])
        maximum = np.max(errors, axis=0)
        close(maximum, 0., 2.e-10)
        out[m] = maximum.tolist()
    return out


def seams():
    h = .125
    x = cam.lattice(h)
    dP = np.broadcast_to([-1., 0.], x.shape)
    c = cam.material(x)[0]
    e = exact()
    trial = qs.fit(x, dP, h*np.array([.25, .33]), h, method="blend5")
    v, d = trial.apply(x[..., 0]**6)
    u, a = .25, qs.A
    close([v/h**6-(u**6+15*a*u**4+45*a*a*u*u+15*a**3),
           d/h**5-(6*u**5+60*a*u**3+90*a*a*u)],
          [float(R(e["sixth"])), float(R(e["sixth_jvp"]))], 1.e-11)
    errors = {}
    for p in (0., qs.RHO, -qs.RHO, 1., 1.-qs.RHO, 1.+qs.RHO):
        q = h*np.array([p, .21])
        dt = 1.e-6*h

        def sample(t):
            return qs.fit(x+t*dP, dP, q, h, method="blend5").apply(c)
        s = sample(0.)
        fd = (sample(dt)[0]-sample(-dt)[0])/(2*dt)
        close(s[1], fd, 1.e-6)
        errors[str(p)] = abs(s[1]-fd)
    return errors


def fd():
    rows = []
    for v, h in itertools.product(range(3), cam.STEPS):
        model = cam.Camera(1, 2, v)
        x = cam.lattice(h)
        c = cam.material(x)[0]
        q = model.project(h*np.array(cam.PHASE[2]))[0]
        dt = 1.e-5*h
        for m in (*METHODS, "truth"):
            values = []
            row = dict(method=m, v=v, h=h)
            try:
                for t in (0., -dt, dt):
                    if m == "truth":
                        values.append(model.truth(q, h, t)[2])
                    else:
                        P, dP, _, _ = model.project(x, t)
                        values.append(qs.read(kernel(m, P, dP, q, h), c))
                y = values[0][1]
                d = (values[2][0]-values[1][0])/(2*dt)
                row.update(analytic=y, fd=d, absolute=abs(y-d))
            except ERRORS as exc:
                row.update(failure=str(exc))
            rows.append(row)
    return rows


def stress():
    x = cam.lattice(1.)
    dp = np.broadcast_to([-1., 0.], x.shape)
    shape = x.shape[:2]
    result = {}
    broken = x.copy()
    broken[18, 22, 0] = np.nan
    for name, P, q, opts in [
        ("narrow", x, [.5, .5], {"a": .16}),
        ("missing", broken, [0., 0.], {}),
        ("half_plane", x, [0., 0.], {"mask": x[..., 0] > 0}),
        ("rank_defect", x, [0., 0.], {"mask": abs(x[..., 1]) <= 1}),
        ("six_endpoint", x, [0., 0.], {"mask": ((x >= -2) & (x <= 3)).all(axis=-1)}),
        ("over_edge", x, [13., 0.], {}),
    ]:
        try:
            k = qs.fit(P, dp, q, 1., **opts)
        except ERRORS as exc:
            result[name] = dict(rejection=str(exc))
        else:
            result[name] = k.diagnostics
    big = cam.lattice(2., n=18)
    bigdp = np.broadcast_to([-1., 0.], big.shape)
    short = qs.fit(big, bigdp, [0., 0.], 2., method="short5")
    got = float(short.w@(big[short.index][:, 0]/2.)**4)
    close(got, 6*qs.A**2+qs.A, 1.e-11)
    result["wrong_fourth"] = dict(actual=got, expected=3*qs.A**2)
    # A nonlinear screen map. Exact projected constraints need not imply
    # exact physical moments, even for positive weights.
    P = x.copy()
    P[..., 0] += .012*x[..., 0]**2
    result["nonlinear"] = {}
    for m in ("entropy5", "blend5"):
        try:
            sol = qs.fit(P, dp, [.25+.012*.25**2, .31], 1., method=m)
        except ERRORS as exc:
            result["nonlinear"][m] = dict(rejection=str(exc))
            continue
        ax = x[sol.index][:, 0]-.25
        result["nonlinear"][m] = dict(physical_errors=[float(sol.w@(ax**i)-mu)
            for i, mu in enumerate([0., qs.A, 0., 3*qs.A**2, 0.], 1)], **sol.diagnostics)
    return result


def run():
    return dict(certificate=exact(), affine=affine(), seam=seams(), stress=stress(), fd=fd())


if __name__ == "__main__":
    a = run()
    print(a["certificate"], a["affine"], a["seam"], a["stress"])
    for m in (*METHODS, "truth"):
        z = [r for r in a["fd"] if r["method"] == m]
        print(m, max((r["absolute"] for r in z if "absolute" in r), default=None),
              [r for r in z if "failure" in r])
