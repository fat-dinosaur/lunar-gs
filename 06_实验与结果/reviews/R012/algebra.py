"""Frobenius-orthonormal coordinates, compatibility tests and adverse examples."""

import numpy as np
from numpy.linalg import norm
from itertools import combinations
from g13 import tr, SIGMA, rms


def basis(n):
    out = []
    for i, j in zip(*np.triu_indices(n)):
        M = np.zeros((n, n))
        M[i, j] = M[j, i] = 1
        out.append(M / norm(M))
    return np.array(out)


B2, B3 = basis(2), basis(3)


def coord(A, B=B2):
    return np.einsum("...ij,kij->...k", A, B)


def linear(J):
    return coord(J[:, None] @ B3 @ tr(J[:, None])).transpose(0, 2, 1).reshape(-1, 6)


def dual(J):
    n = np.cross(J[:, 0], J[:, 1])
    out = []
    for i, j in combinations(range(len(n)), 2):
        b = np.cross(n[i], n[j])
        if norm(b) < 1e-14:
            raise ValueError("duplicate kernel: compare entire restrictions instead")
        b /= norm(b)
        row = np.zeros((len(n), 3))
        for m, sign in ((i, 1), (j, -1)):
            w = np.linalg.solve(J[m] @ J[m].T, J[m] @ b)
            assert norm(w @ J[m] - b) < 2e-12
            row[m] = sign * coord(np.outer(w, w))
        out.append(row.ravel() / norm(row))
    return np.array(out)


def stress():
    # Three coordinate planes plus x+y+z=0. All pair tests pass, all 2D blocks SPD.
    I = np.eye(3)
    v = np.ones(3) / np.sqrt(3)
    Q = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
    J = np.stack([I[[0, 1]], I[[0, 2]], I[[1, 2]], Q])
    H = I - 1.1 * np.outer(v, v)
    F = J @ H @ tr(J)
    D = dual(J)
    A = linear(J)
    z = coord(F).ravel()
    S = 0.9875 * (I - np.outer(v, v))
    r = coord(J @ S @ tr(J) - F).ravel()
    gradient = np.einsum("i,ijk->jk", A.T @ r, B3)
    assert np.linalg.matrix_rank(D) == np.linalg.matrix_rank(A) == 6
    assert norm(D @ z) < 1e-14 and np.linalg.eigvalsh(F).min() > 0
    assert np.linalg.eigvalsh(gradient).min() > -1e-13 and norm(gradient @ S) < 1e-13
    assert abs(r @ r - 0.0125) < 1e-13
    rec = dict(
        indefinite=dict(
            min_block_eig=np.linalg.eigvalsh(F).min(),
            extension_min_eig=np.linalg.eigvalsh(H).min(),
            psd_inf=norm(r),
            dual_error=norm(D @ z),
            dual_certificate_eig=np.linalg.eigvalsh(gradient),
        )
    )
    # Four nonparallel but coplanar kernels. All pairs agree on the z direction.
    U = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
    U = U / norm(U, axis=1)[:, None]
    J = np.stack([U, np.tile(I[2], (4, 1))], axis=1)
    A = linear(J)
    D = dual(J)
    F = np.tile(np.eye(2), (4, 1, 1))
    F[-1, 0, 0] = 2.0
    z = coord(F).ravel()
    gap = norm(z - A @ np.linalg.lstsq(A, z, rcond=None)[0])
    assert norm(D @ z) < 1e-14 and np.linalg.matrix_rank(D) == 3
    assert np.linalg.matrix_rank(A) == 6 and abs(gap - 0.5) < 1e-13
    rec["coplanar"] = dict(rank_pair=3, rank_primal=6, dual_error=norm(D @ z), distance=gap)
    # The two-view orthogonal projection can exit the positive cone.
    F = np.array([[[1.0, 0.0], [0.0, 1.0]], [[9.0, 2.9], [2.9, 1.0]]])
    J = np.stack([I[[0, 1]], I[[0, 2]]])
    d = dual(J)[0]
    z = coord(F).ravel()
    fit = np.einsum("ik,kab->iab", (z - d * (d @ z)).reshape(-1, 3), B2)
    assert np.linalg.eigvalsh(F).min() > 0 and np.linalg.eigvalsh(fit).min() < 0
    rec["pair_outside"] = dict(
        projected_min_eig=np.linalg.eigvalsh(fit).min(), relaxed_distance=abs(d @ z)
    )
    return rec


def positive_interval(A, S, y):
    # Lower via one necessary half-space. Upper via nearby interior point on that normal.
    w, U = np.linalg.eigh(S)
    gap = norm(A @ coord(S, B3) - y)
    if w[0] > 0:
        return gap, gap, S
    L, s, Vt = np.linalg.svd(A, full_matrices=False)
    assert s[-1] > 1e-12 * s[0]
    best = gap
    d = U[:, 0]
    candidate = S
    for _ in range(12):
        a = coord(np.outer(d, d), B3)
        v = Vt @ a / s
        r = d @ S @ d
        if r < 0:
            best = max(best, np.hypot(gap, r / norm(v)))
        delta = Vt.T @ (v / s) * (-r / (v @ v))
        candidate = S + np.einsum("i,ijk->jk", delta, B3)
        w, U = np.linalg.eigh(candidate)
        d = U[:, 0]
        if w[0] >= -1e-12:
            break
    # A diagonal lift is always feasible, even if the normal iterations stop early.
    X = candidate + np.eye(3) * (max(0.0, -w[0]) + 1.0e-12)
    assert np.linalg.eigvalsh(X).min() > 0
    top = norm(A @ coord(X, B3) - y)
    assert best <= top + 1e-11
    return best, top, X


def physical(s):
    J, K = s["J"], s["K"]
    m, n = J.shape[:2]
    F = J @ SIGMA @ tr(J)
    frozen = F - K @ SIGMA @ tr(K)
    entries = []
    sol = []
    mat = []
    diff = []
    for k, df in zip(K.transpose(1, 0, 2, 3), frozen.transpose(1, 0, 2, 3)):
        A, D = linear(k), dual(k)
        U, sval, Vt = np.linalg.svd(A, full_matrices=False)
        r = 5 if m == 2 else 6
        assert np.linalg.matrix_rank(A) == r and np.linalg.matrix_rank(D) == 3 * m - r
        v = coord(df).ravel()
        delta = Vt[:r].T @ ((U[:, :r].T @ v) / sval[:r])
        S = SIGMA + np.einsum("i,ijk->jk", delta, B3)
        # QR row-space projection avoids squaring the condition number in DD^T.
        W = np.linalg.qr(D.T, mode="reduced")[0]
        e = norm(A @ delta - v)
        ed = norm(W.T @ v)
        assert norm(D @ A) < 1e-12 and abs(e - ed) < 2e-11
        entries.append(
            [
                e,
                ed,
                np.max(abs(D @ v)),
                np.linalg.cond(D),
                sval[0] / sval[r - 1],
                np.linalg.eigvalsh(S).min(),
                norm(S - SIGMA),
            ]
        )
        mat.append(A)
        diff.append(v)
        sol.append(S)
    e, ed, p, cond, condA, lmin, move = np.array(entries).T
    A = np.vstack(mat)
    v = np.concatenate(diff)
    du = np.linalg.lstsq(A, v, rcond=1e-12)[0]
    shared = SIGMA + np.einsum("i,ijk->jk", du, B3)
    reduced = A[:, [0, 3, 5]]
    diag_du = np.linalg.lstsq(reduced, v, rcond=1e-12)[0]
    assert min(lmin) > 0
    eig = np.linalg.eigvalsh(shared).min()
    assert np.min(np.diag(SIGMA) + diag_du) > 0
    count = np.sqrt(m * n)
    low, high, interior = positive_interval(A, shared, v + A @ coord(SIGMA, B3))
    result = dict(
        fixed_rms=norm(frozen) / count,
        free_rms=norm(e) / count,
        shared_relaxed=norm(A @ du - v) / count,
        shared_relaxed_min_m2=eig,
        shared_diagonal_rms=norm(reduced @ diag_du - v) / count,
        min_eigen_m2=lmin.min(),
        max_change_m2=move.max(),
        pair_bound_rms=norm(p) / count,
        max_duality_err=max(abs(ed - e)),
        max_cond_dual=max(cond),
        max_cond_primal=max(condA),
        max_free_residual=norm(K @ np.array(sol) @ tr(K) - F, axis=(-2, -1)).max(),
    )
    result.update(
        shared_lower=low / count, shared_upper=min(high / count, result["shared_diagonal_rms"])
    )
    return result, np.array(sol), interior


if __name__ == "__main__":
    print(stress())
