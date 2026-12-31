"""R362, post-hoc analytic probes. No data files, other projects, or images read."""
import numpy as np

VN = 1.e-8
OFF = np.arange(-3, 4)
V, U = (a.flatten() for a in np.meshgrid(OFF, OFF, indexing="ij"))
ROW = V + 3
GRID = np.arange(-32, 33) / 32.0
DU, DV = 0.12, -0.08
D0 = 100.25
HALF = 255.5


def wave(u, v):
    # Frequencies of the disclosed analytic fixture, expressed in cycles/pixel.
    result = 0.
    for a, b, phase in [(1/11, .5/11, 0), (np.sqrt(2)/9, np.sqrt(2)/18, .25),
                        (1/15, -.75/15, .25), (np.sqrt(3)/10, -.075*np.sqrt(3), 0),
                        (.08, -.15, 0), (.13, .03, .25), (.05, .12, 0), (.16, -.04, .25)]:
        result += np.sin((2*np.pi)*(a*u + b*v + phase))
    return .5 + result/16


def right(u, v):
    return wave(((u-HALF) + D0 + DV*v)/(1-DU), v)


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def score(ref, values):
    """ref has mean zero and unit norm."""
    y = center(values)
    var = np.sum(y*y, axis=-1)
    return np.where(var > ref.size*VN, (y @ ref)/np.sqrt(np.maximum(var, 1.e-100)), -np.inf)


def candidates(x, ref, strip):
    ds = np.arange(64, min(367, x-3)+1)
    scores = score(ref, strip[ROW, x + U - ds[:, None]])
    local = ((scores > 0) & (scores > np.r_[-np.inf, scores[:-1]]) &
             (scores >= np.r_[scores[1:], -np.inf]))
    order = np.argsort(-scores, kind='stable')
    peaks = []
    for j in order[local[order]]:
        if all(abs(int(ds[j])-d) >= 3 for d in peaks):
            peaks.append(int(ds[j]))
            if len(peaks) == 3:
                break
    return [d for d in peaks if 0 <= x-d-7 and x-d+7 <= 511]


def sample(strip, u):
    k = np.floor(u).astype(int)
    frac = u - k
    return strip[ROW, k]*(1-frac) + strip[ROW, k+1]*frac


def knots(slant):
    # The prescribed slopes are exact multiples of 1/25.
    phase = (22*U + 2*V) if slant else (25*U)
    return np.unique(np.r_[-25, phase % 25 - 25, phase % 25, 25])/25.


def exact(ref, strip, anchor, edges):
    # Linear interpolation of the raw taps is affine within EACH common interval.
    y = center(sample(strip, anchor - edges[:, None]))
    a, b = y[:-1], np.diff(y, axis=0)
    n0, n1 = a @ ref, b @ ref
    c = np.sum(a*a, axis=1)
    d = np.sum(a*b, axis=1)
    e = np.sum(b*b, axis=1)
    tmin = np.clip(np.divide(-d, e, out=np.zeros_like(e), where=e > 0), 0, 1)
    if np.min(c + 2*d*tmin + e*tmin*tmin) <= ref.size*VN:
        raise ArithmeticError("variance threshold intersects search domain")
    denom = n1*d - n0*e
    t = np.divide(n0*d - n1*c, denom, out=np.zeros_like(e), where=denom != 0)
    good = (t > 0) & (t < 1)
    interior = (edges[:-1] + np.diff(edges)*t)[good]
    valid = np.sort(np.r_[edges, interior])
    scores = score(ref, sample(strip, anchor - valid[:, None]))
    j = np.argmax(scores)
    return scores[j], valid[j]


def four(ref, strip, anchor, relax):
    # Both paths spend four comparisons even when the fourth is a duplicate.
    r = score(ref, sample(strip, anchor - np.arange(-1., 2.)[:, None]))
    i = int(np.argmax(r))
    curvature = 2*r[1] - r[0] - r[2]
    strict = r[1] > max(0., r[0], r[2]) and curvature > 1.e-6
    if strict:
        shift = np.clip((r[2]-r[0])/(2*curvature), -.5, .5)
    else:
        shift = (i-1)*.5 if relax else 0.
    refined = float(score(ref, sample(strip, anchor - shift)))
    if not (relax or strict):
        return -np.inf, 0.
    return (refined, shift) if refined > r[i] else (r[i], i-1.)


def run():
    rows = []
    max_grid_advantage = -np.inf
    nslots = 0
    for v0 in range(10, 86, 6):
        row = v0 - 47.5
        strip = right(np.arange(512), row + OFF[:, None])
        for x in range(160, 359, 6):
            left = center(wave(x-HALF+U, row+V))
            assert np.mean(left*left) > VN
            left /= np.linalg.norm(left)
            slots = candidates(x, left, strip)
            nslots += len(slots)
            truth = D0 + DU*(x-HALF) + DV*row
            recalled = any(abs(d-truth) <= 1 for d in slots)
            for slant in [False, True]:
                arms = {k: [] for k in ("strict", "four", "grid", "exact", "analytic_grid")}
                edges = knots(slant)
                for disparity in slots:
                    anchor = x-disparity+U - (DU*U+DV*V if slant else 0.)
                    z = anchor - GRID[:, None]
                    grid = score(left, sample(strip, z))
                    oracle = score(left, right(z, row+V))
                    best = exact(left, strip, anchor, edges)
                    max_grid_advantage = max(max_grid_advantage, np.max(grid)-best[0])
                    estimates = [four(left, strip, anchor, False), four(left, strip, anchor, True),
                                 (np.max(grid), GRID[np.argmax(grid)]), best,
                                 (np.max(oracle), GRID[np.argmax(oracle)])]
                    for votes, (rho, step) in zip(arms.values(), estimates):
                        if rho > 0:
                            votes.append((rho, disparity+step))
                for arm, votes in arms.items():
                    selected = max(votes, key=lambda z:z[0])[1] if votes else np.nan
                    near = any(abs(d-truth) <= 1. for _, d in votes)
                    rows.append((int(slant), arm, abs(truth-round(truth)) > .25, recalled, near,
                                 abs(selected-truth)))
    assert len(rows) == 442*10 and max_grid_advantage <= 1.e-9
    print("slots", nslots, "breakpoints", len(knots(True)), "max(grid-exact)", max_grid_advantage)
    print("slope arm phase n recall eligible missing bad bad_no_near bad_with_near mae loss304")
    for k, arm in dict.fromkeys((r[0], r[1]) for r in rows):
        for phase in ("all", "low", "high"):
            g = [r for r in rows if r[0] == k and r[1] == arm and
                 (phase == "all" or r[2] == (phase == "high"))]
            err = np.array([r[-1] for r in g])
            near = np.array([r[-2] for r in g])
            recall = np.array([r[-3] for r in g])
            bad = err > 1.
            missing = np.isnan(err)
            print(k, arm, phase, len(g), recall.sum(), near.sum(), missing.sum(), bad.sum(),
                  (bad & ~near & recall).sum(), (bad & near).sum(), f"{np.nanmean(err):.8f}",
                  f"{np.where(missing,304.,err).mean():.8f}")


if __name__ == "__main__":
    run()
