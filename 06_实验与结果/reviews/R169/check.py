"""Independent deterministic checks of the registered coordinates and expectations."""
from simulate import np, HERE, CASES, METRICS, N, SIGNAL, layout, batch_scores
from theory import circular_moment, harmonic, both, reference
from math import pi, sqrt, exp, log
from scipy.special import ndtr, roots_legendre
import csv

close = np.testing.assert_allclose


def direct():
    # Each (integer x, integer y) with a strictly positive bilinear coefficient.
    for case in CASES:
        _, shift, sa, sb, sc = case
        lookup, means = layout(case)
        addresses = set()
        blocks = {}
        for track, step in enumerate((3, shift)):
            for k, x0 in enumerate((0, step, 3, step+3, 3, step+3)):
                for p, (x, y) in enumerate(((0, 0), (10, 0), (0, 10))):
                    cx, cy = x0+x+.5, y+.5
                    points = {(int(k >= 4), track, j, i)
                              for i in range(-8, 21) for j in range(-1, 13)
                              if abs(i-cx) < 1. and abs(j-cy) < 1.}
                    assert len(points) == 4
                    blocks[track, k, p] = points
                    addresses.update(points)
        addresses = sorted(addresses)
        assert len(addresses) == len(means)
        index = {q: i for i, q in enumerate(addresses)}
        for key, points in blocks.items():
            assert {index[q] for q in points} == set(lookup[key])
        # Deterministic test input independent of the Monte Carlo streams.
        n = np.arange(len(addresses), dtype=float)
        noise = np.sin(.21*n*n+.17*n)+np.cos(.7*n)
        raw = (noise+means)[None, :]
        v = np.zeros((2, 6, 3))
        for (track, k, p), points in blocks.items():
            if track == 0:
                name = sa if k in (1, 2, 4) else "0"
            else:
                name = sb if k == 1 else sc if k in (2, 4) else "0"
            v[track, k, p] = sum(noise[index[q]] for q in points)/4+SIGNAL[name][p]/2
        r = [np.corrcoef(v[:, k, :])[0, 1] for k in range(6)]
        win = r[0] >= r[1]
        val, fresh = (r[2], r[4]) if win else (r[3], r[5])
        scores, _ = batch_scores(raw, lookup)
        close(scores[0], [win, r[2], r[3], val, fresh, val-fresh], atol=2.e-14, rtol=0.)
    print("all 10 positive support, deterministic signals and Pearson checks passed")


def integrals():
    # Evaluate the Laplace integral, not its series, by x=sin(theta)^2.
    x, w = roots_legendre(72)
    t = (x+1)*pi/4
    q = 2.*np.cos(t)**2*w*pi/4
    z = np.sin(t)**2
    result = []
    for m, rho in ((1, 2/3), (2, .5)):
        kernel = (1.-rho**2*np.outer(z, z))**(-1.-m/2)
        value = m*rho/(2*pi)*(q @ kernel @ q)
        exact, tail = circular_moment(m, rho)
        result.append(abs(value-exact))
        assert tail < 2.e-21
    # Independently integrate two shifted-normal directions via their polar density.
    def density(angle):
        c = np.cos(angle)
        return (exp(-.5)+sqrt(2*pi)*c*np.exp((c*c-1)/2)*ndtr(c))/(2*pi)
    theta, delta = x*pi, (x+1)*pi/2
    wx, wd = w*pi, w*pi/2
    distribution = density(theta)
    close(wx@distribution, 1., atol=3.e-13, rtol=0.)
    result.append(abs((wx*distribution)@np.cos(theta)-harmonic(1)))
    inner = (density(theta[:, None]+delta)+density(theta[:, None]-delta))@(wd*delta/pi)
    direct_p = (wx*distribution)@inner
    direct_selected = harmonic(1)*(wx*distribution*np.cos(theta))@inner
    result.extend(abs(np.array([direct_p, direct_selected])-both()))
    assert max(result) < 2.e-13
    print("quadrature vs series max absolute discrepancy", max(result))


def reports():
    with (HERE/"means.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(CASES)*len(METRICS) == 60
    assert len({(r["case"], r["metric"]) for r in rows}) == 60
    for i, case in enumerate(CASES):
        block = {r["metric"]: r for r in rows if r["case"] == case[0]}
        expected = reference(case)
        for metric in METRICS:
            row = block[metric]
            assert int(row["stream"]) == i and int(row["n"]) == N
            mean = float(row["empirical"])
            err = mean-expected[metric]
            width = {"choose1": 1., "difference": 4.}.get(metric, 2.)
            radius = width*sqrt(log(120000.)/(2*N))
            close([float(row["exact"]), float(row["error"]), float(row["tolerance"])],
                  [expected[metric], err, radius], rtol=0., atol=1.e-14)
            assert abs(err) <= radius and row["passed"] == "1"
            if metric == "difference" and expected[metric] != 0.:
                assert mean*expected[metric] > 0.
        obs = {k: float(b["empirical"]) for k, b in block.items()}
        close(obs["selected"]-obs["fresh"], obs["difference"], atol=1.e-13, rtol=0.)
        close(obs["choose1"]*N, int(block["choose1"]["choose1_count"]))
    print("registered rows and error limits passed, maximum error fraction",
          max(abs(float(r["error"]))/float(r["tolerance"]) for r in rows))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("require assertions")
    direct()
    integrals()
    reports()
