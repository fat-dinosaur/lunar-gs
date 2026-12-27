"""Independent finite differences and nuisance elimination. Deterministic, no data fitting."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import context, special, worst
from model import (basis, material, vectors, unit, tangent, covariance, project, target,
                   complement, describe, geometry, LAWS, RIM, XY, R, SIGMA)
import numpy as np

N = len(XY)
close = np.testing.assert_allclose


def evaluate(t, a, sun, law, coeff, shift):
    # Project each fixed detector ray back to the nearby graph by contraction.
    view = vectors(a)
    means = []
    for i, (s, v) in enumerate(zip(sun, view, strict=True)):
        x = XY.copy()
        for _ in range(9):
            z = basis(x)[0]@(t*coeff)
            x = XY+t*shift[i]+z[:, None]*a[i]
        _, grad = basis(x)
        p = np.einsum("j,njk->nk", t*coeff, grad)
        normal = unit(np.column_stack([-p, np.ones(N)]))
        m, e = normal@s, normal@v
        assert min(m.min(), e.min()) > 0.
        response = {"Lambert": m, "LS": m/(m+e), "mix": .5*m+m/(m+e)}[law]
        rho = material("strong", x)[0]*np.exp(t*(.21+.04*x[:, 0]-.02*x[:, 1]))
        means.append(rho*response)
    return np.concatenate(means)


def derivatives():
    a, sun = geometry("primary")
    shift = np.array([[0., 0.], [.5, -.2], [.1, .6], [-.4, -.7]])
    worst_error = 0.
    for law in LAWS:
        (g, s, b), _ = tangent(a, sun, law, *material("strong"))
        for c in np.vstack([np.eye(3), [.3, -.2, .7]]):
            delta = 1.e-5
            fd = (evaluate(delta, a, sun, law, c, shift)-
                  evaluate(-delta, a, sun, law, c, shift))/(2*delta)
            analytic = (g+s)@c+b@np.r_[.21+.04*XY[:, 0]-.02*XY[:, 1], shift[1:].ravel()]
            worst_error = max(worst_error, float(np.max(abs(analytic-fd))))
    assert worst_error < 5.e-10
    print("max absolute central difference error", worst_error)


def contrasts():
    # Eliminate material by dividing by nominal intensity, then differencing.
    # Covariance is propagated, including the repeated reference.
    a, light = geometry("reserve")
    for v in (2, 4):
        for corr in (-.2, .8):
            cov = covariance(v, corr)
            u = .1*SIGMA*np.cos(np.arange(v*N))
            cov += np.outer(u, u)  # also spatially correlated
            for law in LAWS:
                blocks, mean = tangent(a[:v], light[:v], law, *material("strong"))
                g, h, b = blocks
                d = np.kron(np.column_stack([-np.ones(v-1), np.eye(v-1)]), np.eye(N))/mean
                close(d@b[:, :N], 0., atol=2.e-14)
                l = np.linalg.cholesky(d@cov@d.T)
                yy = np.linalg.solve(l, d@np.column_stack((g+h, b[:, N:])))
                fit = yy[:, 3:]@np.linalg.lstsq(yy[:, 3:], yy[:, :3], rcond=1.e-12)[0]
                ref = yy[:, :3]-fit
                p, q, _ = project(blocks, cov)
                z = p+q
                close(z.T@z, ref.T@ref, atol=1.e-10, rtol=1.e-10)
                for ell in (np.eye(3)[0], RIM):
                    info, sd, w = target(z, ell, np.linalg.norm(z))
                    assert info > 0.
                    row = np.linalg.solve(np.linalg.cholesky(cov).T, w)
                    close(row@b, 0., atol=2.e-12)
                    close(row@(g+h), ell, atol=2.e-12)
                    close(row@cov@row, sd**2, rtol=1.e-11)
    # Rank loss: the first coefficient by itself is not a function of the mean.
    design = np.array([[1., 1., 0.], [0., 0., 1.]])
    assert target(design, np.eye(3)[0], 2.)[:2] == (0., np.inf)
    close(target(design, np.array([1., 1., 0.]), 2.)[1], 1.)
    assert np.linalg.pinv(design.T@design)[0, 0] > 0.


def compare():
    seen = {}
    for row in context():
        key = (row["site"], row["law"], row["material"], row["offsets"], row["corr"])
        mat = np.array([[row[f"I{min(i,j)}{max(i,j)}"] for j in range(3)] for i in range(3)])
        close(mat[0, 0], row["geom"]+row["normal"]+row["cross"], atol=1.e-11)
        assert np.linalg.eigvalsh(mat)[0] > -1.e-10
        if row["views"] == "AA_same":
            if row["law"] == "Lambert":
                close(row["normal"], 0., atol=1.e-20)
                close(row["geom_eff"], row["pit_eff"], atol=1.e-11)
            elif row["material"] == "flat":
                assert row["geom_eff"] == 0. and row["pit_eff"] > 0.
        seen[key, row["views"]] = mat
    for (key, view), m in seen.items():
        if view in ("A", "B"):
            assert np.linalg.eigvalsh(seen[key, "AB"]-m)[0] > -1.e-9
        if key[3]:
            fixed = (*key[:3], 0, key[4])
            assert np.linalg.eigvalsh(seen[fixed, view]-m)[0] > -1.e-9
    for r in special():
        if r["power"] == 0.:
            continue
        assert r["geom_eff"] > 0.
        if r["case"] == "cancel":
            assert r["I00"] < 1.e-20 and r["pit_eff"] == 0.
        else:
            close(r["I00"], 4*r["geom"], rtol=1.e-10)
    rates = {}
    for r in worst():
        if r["views"] == "A":
            assert r["known_min"] < 1.e-20
        else:
            assert r["known_min"] > 0.
        if r["gamma"] > 0:
            key = r["site"], r["views"], r["law"]
            ratio = r["free_I00"]/r["gamma"]**2
            close(ratio, rates.setdefault(key, ratio), rtol=1.e-7)


def alias():
    # Single detector pair, symmetric views, overhead Lambert. Keep exactly the same
    # smooth material in two worlds. A first-order identifiable coefficient aliases.
    a, u = .4, .4
    depth = u*np.exp(.5*(u/R)**2)/a
    p = u**2/(a*R**2)
    rho = lambda x: .25*(1.+.03*np.sin(np.pi*x/u)+(np.sqrt(1.+p*p)-1.)*
                           np.sin(.5*np.pi*x/u)**2)
    for sign in (-1., 1.):
        x = sign*u
        h = -depth*np.exp(-.5*(x/R)**2)
        close(x, -sign*a*h, atol=1.e-14)
        close(rho(x)/np.sqrt(1.+(-x*h/R**2)**2), rho(0.), atol=1.e-14)
    assert depth*a*np.exp(-.5)/R < 1.
    assert .25*.03*np.pi/u*a > 0.
    print("exact alias at depth (m)", depth)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    derivatives()
    contrasts()
    compare()
    alias()
    print("all local checks passed")
