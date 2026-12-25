"""Deterministic development experiment; no image data inputs."""

import json, sys
from itertools import product
from camera import HERE, dump, np
from phase import BOUND, Q, wrap, motion, Domain, Harmonics, grid, keep_cells

SEED = 701031
THETA = np.array([17.4, 0.37])
TRUE = np.array([0.13, 0.10, 0.09])
PHI = np.array([0.17, -0.21, 0.11])
COUNT = 256
TARGET = np.array([2.0, 0.5])


def scene(q, d, model):
    # The synthetic continuous field covers both windows. No interpolation from one
    # sampled frame into the other, and no privileged phase information for recovery.
    means = []
    for pos, t in zip(model.sample, (0.0, 1.0)):
        arg = 2 * np.pi * ((pos - t * d) @ q.T - PHI[: len(q)])
        y = 0.5 + np.cos(arg) @ TRUE[: len(q)]
        assert y.min() > 0 and y.max() < 1
        means.append(y)
    return means


def geometry(q, A, g, offsets):
    model = Harmonics(q, A, offsets)
    M = q @ motion(g)
    obs = scene(q, motion(g) @ THETA, model)
    y, rad = model.extract(obs, 0.0)
    assert max(abs(wrap(y - M @ THETA))) < 1e-11 and max(rad) == 0.0
    k, lo, hi = Domain(M).solve(y, rad)
    assert len(k) and np.any(((lo <= THETA + 1.0e-9) & (hi >= THETA - 1.0e-9)).all(axis=1))
    return dict(
        M=M,
        rank=np.linalg.matrix_rank(M),
        phases=y,
        branches=len(k),
        integers=k,
        lower=lo,
        upper=hi,
        diameter=np.ptp(np.vstack([lo, hi]), axis=0),
        worst_displacement_m=np.max(abs(np.r_[lo[:, 0], hi[:, 0]] - THETA[0])),
    )


def noise(q, A, g, offsets, half, sigma, seed):
    scene_fit = Harmonics(q, A, offsets, half=half)
    d = motion(g)
    M = q @ d
    mean = scene(q, d @ THETA, scene_fit)
    Z = np.random.Generator(np.random.PCG64(seed))
    z = Z.standard_normal((2, COUNT, len(mean[0])))
    Y = np.asarray(mean)[:, None, :] + sigma * z
    phases, widths = scene_fit.extract(Y, sigma)
    ok = (abs(wrap(phases - M @ THETA)) <= widths + 1e-11).all(axis=1)
    dom = Domain(M)
    lost = 0
    unique = 0
    correct = 0
    spans = []
    maxbands = 0
    empty = 0
    multi = 0
    # Existence and coverage of continuous solutions. The detector cannot read THETA.
    for covered, y, rad in zip(ok, phases, widths):
        k, lo, hi = dom.solve(y, rad)
        if len(lo) == 0:
            empty += 1
            assert not covered
            continue
        if covered:
            lost += int(not ((lo <= THETA + 1e-8) & (hi >= THETA - 1e-8)).all(axis=1).any())
        multi += int(len(lo) > 1)
        diam = hi.max(axis=0) - lo.min(axis=0)
        spans.append(diam)
        good = bool((diam < TARGET).all())
        unique += good
        correct += bool(good and covered)
        maxbands = max(maxbands, len(lo))
    assert lost == 0
    return dict(
        width_px=2 * half + 1,
        sigma=sigma,
        min_singular=scene_fit.singular,
        mean_halfwidth_cycles=widths.mean(axis=0),
        coverage=int(ok.sum()),
        empty=empty,
        multi=multi,
        max_branches=maxbands,
        diameter_small=unique,
        covered_and_small=correct,
        median_span_if_nonempty=np.median(spans, axis=0) if spans else None,
        max_halfwidth_over_runs=widths.max(),
    )


def robust_design(g):
    # Exploratory comparison of third frequencies. The box is a difference set.
    options = np.array(
        [
            [1 / 4, 0],
            [1 / 9, 0],
            [1 / 10, 0],
            [1 / 11, 0],
            [1 / 11, 1 / 13],
            [1 / 12, 1 / 9],
            [1 / 11, 1 / 7],
        ]
    )
    out = []
    for q3 in options:
        M = np.vstack([Q[:2], q3]) @ motion(g)
        d = Domain(M, 2 * BOUND)
        gap = d.separation()
        nonzero = d.separation(True)
        out.append(dict(q3=q3, global_gap=gap, nonzero_gap=nonzero))
    return out


def additional(g):
    # A third image seeing the same stripes at a different disparity; no real scene assumed.
    old = abs(g[0]) / 8
    span = 2 * BOUND[0] * old
    K = int(np.floor(span))
    r = K / (K + 1)
    n = np.arange(1, K + 1)
    results = []
    for ratio in (1.0, 2.0, 0.5, 2 / 3, r, 1 + r, 1 / (K + 1)):
        phase_sep = np.min(abs(wrap(n * ratio)))
        res = []
        for k in range(1, K + 2):
            for j in range(-1, int(np.ceil(span * ratio)) + 2):
                left = max(0.0, k - 0.5)
                right = min(span, k + 0.5)
                if right < left:
                    continue
                x = np.clip((k + j) / (1 + ratio), left, right)
                res.append((max(abs(x - k), abs(ratio * x - j)), k, j, x))
        peak = min(res)
        results.append(
            dict(
                ratio=ratio,
                at_centres=phase_sep,
                nonzero_base_branch_gap=peak[0],
                worst_indices=peak[1:3],
                height_difference_m=peak[3] / old,
            )
        )
    if K + 1 / (K + 2) <= span <= K + 1 - 1 / (K + 2):
        assert abs(results[-1]["nonzero_base_branch_gap"] - 1 / (K + 2)) < 1e-12
    return dict(first_phase_per_m=old, span=span, K=K, cases=results)


def coarse_scan(M):
    # Exploratory sub-grid shift stress test. Keep a distribution, not only failures.
    rows = []
    for h in np.arange(201) / 10:
        ans = grid(M, [h, 0.37], [5.0, 0.5])
        if ans["best"] + 1.0e-10 < ans["nearest_true_branch"]:
            rows.append(dict(truth=[h, 0.37], **ans))
    return dict(n=201, strictly_wrong=len(rows), first=rows[0] if rows else None)


def resolve(A, g, off):
    variants = {
        "column": Q[:1],
        "diagonal": np.array([[1 / 8, 1 / 10]]),
        "row": Q[1:2],
        "two": Q[:2],
        "harmonic": np.vstack((Q[:2], 2 * Q[0])),
        "three": Q,
    }
    analytic = {key: geometry(q, A, g, off) for key, q in variants.items()}
    assert analytic["two"]["branches"] > 1
    assert analytic["two"]["branches"] == analytic["harmonic"]["branches"]
    assert analytic["three"]["branches"] == 1 and max(analytic["three"]["diameter"]) < 1e-8
    M = Q @ motion(g)
    grids = [grid(M, THETA, steps) for steps in ([5.0, 0.5], [0.1, 0.01])]
    assert grids[0]["true_within_gate"] == 0 and grids[1]["true_within_gate"] > 0
    cases = [noise(Q, A, g, off, w, s, SEED) for w in (16, 4) for s in (0.01, 0.03)]
    return dict(
        g=g,
        A=A,
        offsets=off,
        exact=analytic,
        grid=grids,
        noise=cases,
        stress=coarse_scan(M),
        frequency_choice=robust_design(g),
        extra_view=additional(g),
    )


def rescue(M, theta, steps, tol):
    # No true depth in the selector. The phase is an ideal observation here.
    z = wrap(M @ theta)
    h, b = [np.linspace(-a, a, round(2 * a / d) + 1) for a, d in zip(BOUND, steps)]
    pts = np.array(list(product(h, b)))
    residual = abs(wrap(pts @ M.T - z))
    assert np.allclose([len(h) - 1, len(b) - 1], 2 * BOUND / steps, atol=1e-10, rtol=0)
    masks, gate = keep_cells(M, z, tol, pts, np.asarray(steps) / 2)
    truth = (abs(pts - theta) <= np.asarray(steps) / 2 + 1.0e-12).all(axis=1)
    assert truth.any() and masks[truth].all()
    return dict(
        theta=theta,
        steps=steps,
        total=len(pts),
        safe_kept=masks.sum(),
        point_gate_kept=(residual <= tol + 1.0e-12).all(axis=1).sum(),
        true_cells=truth.sum(),
        gate=gate,
    )


def profile(A, g, off, theta, steps):
    # Equal exposure, shared unknown contrast vector, independent constant offsets.
    m = Harmonics(Q, A, off)
    d = motion(g)
    y0, y1 = scene(Q, d @ theta, m)
    y = np.r_[y0, y1]

    def loss(cand):
        p0, p1 = m.sample
        z = 2 * np.pi * np.vstack([p0, p1 - d @ cand]) @ Q.T
        O = np.repeat(np.eye(2), len(p0), axis=0)
        P = np.column_stack((O, np.cos(z), np.sin(z)))
        return float(np.linalg.norm(y - P @ np.linalg.lstsq(P, y, rcond=None)[0]))

    h, b = [np.linspace(-a, a, round(2 * a / dh) + 1) for a, dh in zip(BOUND, steps)]
    pts = np.array(list(product(h, b)))
    err = np.array([loss(x) for x in pts])
    i = np.argmin(err)
    truth = loss(theta)
    assert truth < 1.0e-11
    mask = (abs((pts - theta) @ (Q @ d).T) < 0.5).all(axis=1)
    return dict(
        best_point=pts[i],
        best_loss=err[i],
        min_true_loss=err[mask].min(),
        offgrid_truth_loss=truth,
        coarse_truth_branch=mask[i],
    )


def alias():
    q = np.array([[0.25, 0.0]])
    a = Harmonics(q, np.eye(2), np.zeros((2, 2)))
    points = a.sample[0]
    x = points[:, 0]
    y = points[:, 1]
    mask = ((x % 2) == 0) & ((y % 2) == 0)
    f = lambda d: 0.5 + 0.1 * np.cos(2 * np.pi * (x - d) / 4)
    gap = abs(f(0.5) - f(-0.5))
    failed = False
    try:
        Harmonics(q, np.eye(2), np.zeros((2, 2)), stride=2)
    except ValueError:
        failed = True
    assert failed and gap[mask].max() < 1e-14 and gap.max() > 0.1
    return dict(
        coarse_reject=failed,
        coarse_max_abs=gap[mask].max(),
        native_max_abs=gap.max(),
        h_delta_m=1 / 0.4,
    )


def run():
    cam = json.loads((HERE / "camera.json").read_text(encoding="utf8"))
    uv = np.array([p["centre_px"] for p in cam["views"]])
    real = resolve(np.array(cam["A"]), np.array(cam["g"]), np.rint(uv) - uv)
    ctrl = resolve(np.eye(2), [0.4, 0.03], np.zeros((2, 2)))
    M = Q @ motion(real["g"])
    stress = np.array([0.0, 0.37])
    special = grid(M, stress, [6.4, 0.5], err=0.1)
    assert special["true_within_gate"] == 0 and special["within_gate"] > 0
    aux = dict(
        false_grid=special,
        ordinary_gate=rescue(M, THETA, [5.0, 0.5], 0.005),
        safe=rescue(M, stress, [6.4, 0.5], 0.005),
        optical_profile=profile(real["A"], real["g"], real["offsets"], stress, [6.4, 0.5]),
    )
    return dict(
        seed=SEED,
        count=COUNT,
        theta=THETA,
        Q=Q,
        box=BOUND,
        ctrl=ctrl,
        probe=real,
        alias=alias(),
        extra=aux,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    result = run()
    path = HERE / "results.json"
    text = dump(result)
    if sys.argv[1:] == ["--save"]:
        path.write_text(text, encoding="utf8", newline="\n")
    else:
        assert sys.argv[1:] == [] and text == path.read_text(encoding="utf8")
    for kind in ("ctrl", "probe"):
        d = result[kind]
        print(kind, {k: v["branches"] for k, v in d["exact"].items()}, d["stress"])
        print(dump(d["noise"]))
