"""Pre-registered two-channel witness, no fitted nuisance parameters."""
import numpy as np


def experiment(layer, penalty, r=-.5):
    """Unit preconditioner. s controls half-difference only, not the common input."""
    s = np.array([-1., 0., 1.])
    if penalty is None:
        H = np.array([[2.+layer**2]])
        f = (s-layer*r)[None]
        alpha, beta = np.array([.42]), np.array([.62])
        w = 1.
    else:
        c = .05
        H = np.array([[2.+layer**2, c*layer], [c*layer, c**2+penalty]])
        f = np.stack([s-layer*r, np.full(len(s), -c*r)])
        alpha, beta = np.array([.42, .68]), np.array([.62, .30])
        w = penalty/(c**2+penalty)
    eig_min = np.linalg.eigvalsh(H).min()
    eye, B = np.eye(len(H)), np.diag(beta)
    A = np.diag(alpha)@H
    transition = np.block([[eye-A, B], [-A, B]])
    spectral = float(max(abs(np.linalg.eigvals(transition))))
    if eig_min <= 0 or spectral >= 1:
        raise ArithmeticError("stability not certified")
    exact = np.linalg.solve(H, f)
    np.testing.assert_allclose(exact[0], (s-w*r*layer)/(2+w*layer**2), atol=1e-14, rtol=0)
    x, velocity = np.zeros_like(f), np.zeros_like(f)

    def record(t):
        h = t[0]
        odd = (h[2]-h[0])/2
        even = (h[2]+h[0])/2
        np.testing.assert_allclose(even, h[1], atol=1e-13, rtol=0)
        residual_bound = np.linalg.norm(H@t-f, axis=0).max()/eig_min
        if np.linalg.norm(t-exact, axis=0).max() > residual_bound+1.e-12:
            raise ArithmeticError("residual inequality")
        return dict(zero=float(h[1]), odd=float(odd), even=float(even),
                    plus=float(h[2]), minus=float(h[0]),
                    abs_error_plus=float(abs(h[2]-1)), abs_error_minus=float(abs(h[0]+1)),
                    residual_bound=float(residual_bound))

    data = {"limit": record(exact)}
    for i in range(1, 16001):
        velocity = beta[:, None]*velocity-alpha[:, None]*(H@x-f)
        x += velocity
        if i in (1, 40, 400, 16000):
            data[str(i)] = record(x)
    np.testing.assert_allclose(x, exact, atol=1e-10, rtol=0)
    return dict(spectral_radius=spectral, eig_min=float(eig_min), steps=data)


def run():
    out = {}
    for label, penalty in (("locked", None), ("regularized", .025), ("free", 0.)):
        data = {mode: experiment(l, penalty) for mode, l in
                (("normalized", 0.), ("layers", .5), ("reversed", -.5))}
        for mode in ("40", "limit"):
            z, h, rev = (q["steps"][mode] for q in data.values())
            np.testing.assert_allclose([h["even"], h["odd"]], [-rev["even"], rev["odd"]],
                                       rtol=0, atol=1e-12)
            if mode == "40" or label != "free":
                if not (h["abs_error_plus"] < z["abs_error_plus"]
                        and h["abs_error_minus"] > z["abs_error_minus"]
                        and h["odd"] < z["odd"] and h["zero"] > .01):
                    raise ArithmeticError("one-sided prediction failed")
            else:
                np.testing.assert_allclose([h["zero"], h["plus"]], [0., .5], atol=1e-13, rtol=0)
        out[label] = data
    out["locked_zero_residual"] = experiment(.5, None, r=0.)
    if out["locked_zero_residual"]["steps"]["limit"]["abs_error_plus"] <= .5:
        raise ArithmeticError("expected the reverse counterexample")
    return out
