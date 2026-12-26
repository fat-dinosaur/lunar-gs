"""Can the old two-dimensional central Gaussian footprints also be preserved?"""
import numpy as np
from numpy.linalg import norm

from rays import intercept


def jacobians(ob, uv, heights, step, axis, frequency):
    # Differentiate the physical inverse ray at a constant height, invert its 2x2 block.
    def rays(pixels):
        local_t = (pixels[:, 1]-ob.uv[0, 1])*ob.model.period
        angle = np.outer(np.cos(2*np.pi*frequency*local_t)-1, axis)
        return ob.model.at(pixels, rotation=angle)

    def at(offset):
        return intercept(rays(uv+offset), heights)

    horizontal = np.stack([(at(v)-at(-v))/(2*step) for v in step*np.eye(2)], axis=-1)
    v = rays(uv)[1][:, :2]
    rhs = np.repeat(np.eye(2)[None], len(v), axis=0)
    return np.linalg.solve(horizontal, np.concatenate([rhs, -v[:, :, None]], axis=2))


def sym_basis():
    out = []
    for i in range(3):
        for j in range(i+1):
            mat = np.eye(3)[[i]].T @ np.eye(3)[[j]]
            out.append((mat+mat.T)/(2 if i == j else np.sqrt(2)))
    return np.array(out)


def evaluate(exp, offsets, h, vectors, frequency, step):
    base, candidate = [], []
    for ob, axis, shift in zip(exp.obs, [np.zeros(3), *vectors],
                               [np.zeros_like(exp.obs[0].uv), *offsets], strict=True):
        base.append(jacobians(ob, ob.uv, exp.z, step, np.zeros(3), frequency))
        candidate.append(jacobians(ob, ob.uv+shift, exp.z+h, step, axis, frequency))
    basis = sym_basis()
    std = np.array([.35, .45, .08])
    original = np.diag(std**2)
    frozen, fitted, eig, ranks, gaps = [], [], [], [], []
    for i, j in zip(np.stack(base, axis=1), np.stack(candidate, axis=1), strict=True):
        diff = i@original@i.swapaxes(-1, -2) - j@original@j.swapaxes(-1, -2)
        operator = np.stack([(j@b@j.swapaxes(-1, -2)).ravel() for b in basis], axis=1)
        update, _, rank, _ = np.linalg.lstsq(operator, diff.ravel(), rcond=1e-10)
        new = original+np.einsum("i,ijk->jk", update, basis)
        ranks.append(int(rank))
        eig.append(np.linalg.eigvalsh(new)[0])
        frozen.append(norm(diff))
        fitted.append(norm(diff.ravel()-operator@update))
        if exp.n == 2:
            rays = np.cross(j[:, 0], j[:, 1])
            joint = np.cross(*rays)
            joint /= norm(joint)
            w = np.array([np.linalg.lstsq(m.T, joint, rcond=None)[0] for m in j])
            np.testing.assert_allclose((j.swapaxes(1, 2)@w[:, :, None])[:, :, 0],
                                       np.tile(joint, (2, 1)), atol=1e-11, rtol=0)
            projected = np.einsum("ij,ijk,ik->i", w, i@original@i.swapaxes(-1, -2), w)
            analytic = abs(projected[0]-projected[1])/np.sqrt(np.sum(norm(w, axis=1)**4))
            gaps.append(abs(analytic-fitted[-1]))
            assert gaps[-1] < 1e-11
    count = np.sqrt(len(exp.z)*exp.n)
    # Positive definite gives attainability for the unconstrained linearized fit.
    assert min(eig) > 0
    assert ranks == [5 if exp.n == 2 else 6]*len(exp.z)
    return dict(step_px=step, std_m=std, ranks=sorted(set(ranks)),
                frozen_rms_px2=norm(frozen)/count, fitted_rms_px2=norm(fitted)/count,
                minimum_eigenvalue_m2=min(eig), pair_formula_gap_px2=max(gaps, default=None))
