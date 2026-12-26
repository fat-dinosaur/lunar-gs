"""No-reference paired probe on a synthetic periodic, linearized 2-D renderer."""
import numpy as np

from response import kappa


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def operator():
    n = 7
    y, x = np.indices((n, n)).reshape(2, -1)

    def delta(t):
        return (t[:, None]-t[None, :]+n//2) % n-n//2

    dx, dy = delta(x), delta(y)
    support = (np.abs(dx) <= 1) & (np.abs(dy) <= 1)
    K = np.exp(-.5*(dx**2+dy**2)/.60**2)*support
    K /= K.sum(axis=0)
    X, Y = 2*np.pi*x/n, 2*np.pi*y/n
    c = .5+.07*np.cos(Y)+.05*np.sin(X+2*Y)
    D = .003*np.cos(X)*np.cos(Y)
    mu = K@c
    M = K*(c[None, :]-mu[:, None])
    G = M*dx*np.tan(np.deg2rad(20.))/(1.5*.60**2)
    return K, G, M/3, mu-c, D


def run(avg_kappa):
    K, G, layer, r, D = operator()
    n = len(K)
    I = np.eye(n)
    A = G.T@G+.001*I
    s = np.array([-1., 0., 1.])
    # Fixed for all methods. Step sizes below include the preconditioner.
    pre_h = .5/(np.linalg.norm(G, 2)**2+np.linalg.norm(layer, 2)**2+.001)
    step = np.repeat([.42*pre_h, .68], n)
    beta = np.repeat([.62, .30], n)
    beta_mat = np.diag(beta)

    def evaluate(L, gamma):
        Q = K.T@K+gamma*I
        H = np.block([[A+L.T@L, L.T@K], [K.T@L, Q]])
        f = np.vstack([np.outer(G.T@D, s)-(L.T@r)[:, None],
                       -np.outer(K.T@r, np.ones_like(s))])
        x_star = np.linalg.solve(H, f)
        W = I-K@np.linalg.solve(Q, K.T)
        E = L.T@W@L
        b = L.T@W@r
        spectral = step[:, None]*H
        aug = np.block([[np.eye(2*n)-spectral, beta_mat], [-spectral, beta_mat]])
        radius = float(np.abs(np.linalg.eigvals(aug)).max())
        low = float(np.linalg.eigvalsh(H).min())
        if low <= 0 or radius >= 1:
            raise ArithmeticError("unstable operator")
        x, v = np.zeros_like(f), np.zeros_like(f)
        for _ in range(40):
            v = beta[:, None]*v-step[:, None]*(H@x-f)
            x += v

        def record(t):
            minus, zero, plus = t[:n].T
            odd = (plus-minus)/2
            leak = (plus+minus)/2-zero
            np.testing.assert_allclose(leak, 0., rtol=0, atol=1.e-13)
            bound = np.linalg.norm(H@t-f, axis=0).max()/low
            return dict(rms_zero_m=rms(zero), rms_odd_m=rms(odd), rms_even_minus_zero_m=rms(leak),
                        odd_A=float(np.sqrt(odd@A@odd)),
                        rms_predicted_half_difference=rms(G@odd),
                        rms_residual_half_difference=rms(G@odd-D), bound_joint=float(bound))
        schur = np.linalg.solve(A+E, np.outer(G.T@D, s)-b[:, None])
        np.testing.assert_allclose(schur, x_star[:n], rtol=0, atol=1.e-13)
        return dict(spectral_radius=radius, minimum_eigenvalue=low, norm_b=float(np.linalg.norm(b)),
                    norm_E=float(np.linalg.norm(E, 2)), steps={"40": record(x), "limit": record(x_star)}
                    ), {"40": x[:n], "limit": x_star[:n]}

    output = dict(pre_h=pre_h, rms_input_half_difference=rms(D), rms_common_residual=rms(r),
                  min_eig_K=float(np.linalg.eigvalsh(K).min()))
    for gamma in (0., .025):
        results, full = {}, {}
        for name, multiplier in (("normalized", 0.), ("layers", kappa(.5)),
                                 ("reversed", -kappa(.5)), ("phase_mean", avg_kappa)):
            result, t = evaluate(layer*multiplier, gamma)
            results[name], full[name] = result, t
            for key in ("40", "limit"):
                metrics = result["steps"][key]
                z = full["normalized"][key]
                metrics["rms_plus_vs_normalized_m"] = rms(t[key][:, 2]-z[:, 2])
            a_norm = result["steps"]["limit"]["odd_A"]
            if a_norm > results["normalized"]["steps"]["limit"]["odd_A"]+1.e-13:
                raise ArithmeticError("A contraction failed")
        for key in ("40", "limit"):
            np.testing.assert_allclose(full["layers"][key], -full["reversed"][key][:, ::-1],
                                       atol=1.e-13, rtol=0)
        if gamma == 0:
            np.testing.assert_allclose(full["layers"]["limit"], full["normalized"]["limit"],
                                       rtol=0, atol=1.e-13)
        output[str(gamma)] = results
    return output
