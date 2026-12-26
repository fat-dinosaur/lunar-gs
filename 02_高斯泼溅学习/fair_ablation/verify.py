"""Recompute metrics and independent analytic stress probes without any terrain fits."""
import csv
import itertools
import json
import math

from control import HERE, PINS, Pull, digest, load, np, torch
from analytic import ANG, gaussian


def table(name):
    with (HERE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def assess():
    record = json.loads((HERE/"record.json").read_text(encoding="utf-8"))
    assert record["dependencies"] == PINS and record["threads"] == 1
    for name, pin in record["files"].items():
        assert digest(HERE/name) == pin
    data = table("cells.csv")
    means = table("means.csv")
    names = ("init", "gs", "nadir", "gs_zero", "pull", "pull_zero", "spline", "prior",
             "anchor_same", "anchor_ref")
    assert len(data) == 160 and len(means) == 20
    groups = {}
    for r in data:
        key = tuple(int(r[name]) for name in ("seed", "angle", "diameter", "changed"))
        groups.setdefault(key, {})[r["method"]] = r
        assert r["status"] == "ok"
        for k in "PMF":
            assert float(r["coverage_"+k]) >= float(r["coverage"])
            np.testing.assert_allclose(float(r["pred_"+k])-float(r["truth_"+k]), float(r["e_"+k]))
        assert min(float(r[k]) for k in ("rim", "floor")) >= .75
        assert r["truth_M"] == r["truth_F"]
        ep, em, ef = [float(r["e_"+k]) for k in "PMF"]
        assert float(r["loss"]) == abs(ep-em) and float(r["paint"]) == abs(em-ef)
        np.testing.assert_allclose(float(r["mae"]), sum(float(r["mae_"+k]) for k in "PMF")/3)
    assert set(groups) == set(itertools.product((3, 9), (4, 16), (8, 12), (0, 1)))
    for g in groups.values():
        assert set(g) == set(names)
        for k in ("inputs", "truth_P", "truth_M", "truth_F", "coverage", "rim", "floor"):
            assert len({r[k] for r in g.values()}) == 1
    for r in means:
        vals = [g[r["method"]] for key, g in groups.items() if key[0] == int(r["seed"])]
        for k in r.keys() - {"seed", "method"}:
            np.testing.assert_allclose(float(r[k]), sum(abs(float(v[k])) for v in vals)/8, atol=1.e-12)
    assert len({(r["method"], r["seed"]) for r in means}) == 20
    for seed in (3, 9):
        for name in ("pull", "spline", "prior", "anchor_same", "anchor_ref", "gs_zero", "init"):
            wins = {k: sum(abs(float(g["gs"][k])) < abs(float(g[name][k]))
                           for key, g in groups.items() if key[0] == seed)
                    for k in ("loss", "e_P", "e_M", "e_F", "mae")}
            print(seed, "gs < "+name, wins)


def jacobian(cur):
    n = 33
    y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)-16]*2, indexing="ij")
    opt = cur.ref._Options()
    gs = gaussian(cur, n, ANG, opt)
    pull = Pull(n, n, ANG, opt, 6., dtype=x.dtype)
    pull.c, pull.s = gs.c[None], gs.s[None]
    z = torch.full((1, n, n), .17, dtype=x.dtype)
    g = (.45 + .21*torch.sin(.81*x+.13*y))[None]
    rows = []
    eps = 1.e-5
    for period in (0, 32, 16, 8, 4, 2):
        dz = torch.cos(x*2*math.pi/period)[None] if period else torch.ones_like(z)
        modes = []
        for render in (gs, pull):
            pos = render(z+eps*dz, g)[0]
            neg = render(z-eps*dz, g)[0]
            modes.append(((pos-neg)/(2*eps))[gs.inside.expand_as(pos)])
        a, b = modes
        rows.append(dict(period=period, norm_gs=a.norm().item(), norm_pull=b.norm().item(),
                         cosine=float(a.dot(b)/(a.norm()*b.norm())),
                         relative_difference=float((a-b).norm()/a.norm())))
    assert rows[0]["relative_difference"] < 1.e-5
    return rows


def ambiguous(cur):
    # Two unknown radiance patterns on different planes give exactly the same pair.
    n = 64
    y, u = np.mgrid[:n, :n] - (n-1)/2
    theta = 16.
    sine = math.sin(math.radians(theta))
    z1, z2 = -3.5, 5.5
    period = 2*(z2-z1)*sine
    window = np.exp(-.5*(y/5.)**2)

    def views(z, phase):
        return np.stack([.45+.35*window*np.cos(2*np.pi*(u+s*z)/period+phase)
                         for s in (-sine, sine)])
    v1, v2 = views(z1, 0.), views(z2, math.pi)
    delta = float(np.max(abs(v1-v2)))
    assert delta < 1.e-12
    _, info, weight, _ = cur._guidance(v1, [-theta, theta], .015, True)
    center = (n//2, n//2)
    return dict(period_px=period, first_z_px=z1, second_z_px=z2, max_input_gap=delta,
                center_info=float(info[center]), center_weight=float(weight[center]),
                median_info=float(np.median(info)))


def prior_gradient(cur):
    # Explicit mixed and axis stencils, including the physical boundary.
    y, x = np.mgrid[:8, :11]
    h = .2*np.sin(x*.35+y*.04)+.007*x*y-.015*y
    w = .003+.997*(.5+.5*np.sin(.4*y-.6*x))
    ht = torch.tensor(h[None], requires_grad=True)
    wt = torch.tensor(w[None])
    grad, = torch.autograd.grad(cur._prior(ht, wt, 2), ht)

    def energy(z):
        pure_x = z[:, 2:] - 2*z[:, 1:-1] + z[:, :-2]
        pure_y = z[2:] - 2*z[1:-1] + z[:-2]
        cross = z[1:, 1:] + z[:-1, :-1] - z[1:, :-1] - z[:-1, 1:]
        corners = w[1:, 1:] + w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:]
        return (.5*np.sum(w[:, 1:-1]*pure_x**2) + .5*np.sum(w[1:-1]*pure_y**2)
                + .25*np.sum(corners*cross**2))

    finite = np.zeros_like(h)
    eps = 1.e-5
    for index in np.ndindex(h.shape):
        delta = np.zeros_like(h)
        delta[index] = eps
        finite[index] = (energy(h+delta)-energy(h-delta))/(2*eps)
    diff = float(abs(grad[0].numpy()-finite).max())
    assert diff < 1.e-10
    return dict(voxels=finite.size, max_abs_error=diff)


def scale():
    rho0 = .25**2
    half = math.pi/math.asin(math.sqrt(rho0)/2)
    results = []
    for d in (.25, .5, .75):
        rho = 4*math.sin(math.pi*d/8.)**2
        results.append(dict(gsd_m=d, wavelength_half_m=half*d,
                            ideal_8m_transfer=1/(1+(rho/rho0)**2)))
    return results


def main():
    cur, _ = load()
    assess()
    out = dict(jacobian=jacobian(cur), ambiguous=ambiguous(cur), scale=scale(),
               prior_gradient=prior_gradient(cur))
    print(out)
    (HERE/"stress.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
