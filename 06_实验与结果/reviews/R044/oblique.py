"""R044: finite pixels on an orthographically viewed sheet, synthetic data only."""
from itertools import product
import csv
import io
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "05_算法代码/positive_splat"))
from moment import Stencil

H = .5
TRUE = .02 * H
PIX = .9 * H
Q = H * np.array(list(product([-.45, .45], [-1.35, -.45, .45, 1.35])))
MATERIAL = {
    # sin(a) cos(b) = [sin(a+b)+sin(a-b)]/2
    "cross": [[.10, 2.1, .8, 0], [.10, 2.1, -.8, 0],
              [-.105, .7, .8, 0], [-.105, .7, -.8, 0]],
    "grid": [[.22, 1.2, -.4, .7], [.16, -1.8, 2.15, -.85], [.08, 3.1, 1.45, 1.42]]
}
ANGLES = (30, 40, 50, 55, 60, 65, 70)
BLURS = (None, .25, .5, .75, 1.)
ORDERS = (3, 9)


def trig(angle):
    return np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))


def waves(name):
    a, ku, kv, b = np.array(MATERIAL[name]).T
    return a, ku, kv, b, .49 if name == "grid" else .5


def exact(name, angle, blur, t, n=None, *, terms=None):
    """Return exact area and height tangent. None blur = circular ground Gaussian."""
    c, s = trig(angle)
    a, ku, kv, b, base = waves(name) if terms is None else terms
    k = np.array([ku / c, kv]).T
    if blur is None:
        attenuation = np.exp(-.5 * (.75 * H)**2 * (ku**2 + kv**2))
    else:
        attenuation = np.exp(-.5 * (blur * H)**2 * (k**2).sum(1))
    if n is None:
        box = np.sinc(PIX * k / (2 * np.pi)).prod(1)
    else:
        nodes, weights = np.polynomial.legendre.leggauss(n)
        box = (.5 * np.cos(.5 * PIX * k[..., None] * nodes) @ weights).prod(1)
    amp = a * attenuation * box
    phase = Q @ k.T + b + t * s * k[:, 0]
    return base + np.sin(phase) @ amp, np.cos(phase) @ (amp * s * k[:, 0])


def discrete(angle, n):
    """Call the unchanged E015 kernel for every detector node, only P,dP,q,h."""
    c, s = trig(angle)
    axis = H * np.arange(-24, 25)
    u, v = np.meshgrid(axis, axis)
    p = np.stack([c * u, v], axis=-1)
    dp = np.broadcast_to([-s, 0.], p.shape)
    fields = {}
    for name in MATERIAL:
        a, ku, kv, b, base = waves(name)
        fields[name] = base + np.sin(u[..., None] * ku + v[..., None] * kv + b) @ a
    ans = {name: np.zeros((2, len(Q))) for name in MATERIAL}
    z, weights = np.polynomial.legendre.leggauss(n)
    worst, minimum, res = 0., np.inf, 0.
    for row, center in enumerate(Q):
        for i, j in product(range(n), repeat=2):
            q = center + .5 * PIX * z[[i, j]]
            f = Stencil(p, dp, q, H).fit()
            worst = max(worst, f.condition)
            minimum = min(minimum, min(f.w))
            res = max(res, f.residual)
            for name in MATERIAL:
                ans[name][:, row] += .25 * weights[i] * weights[j] * np.array(f.apply(fields[name]))
    return ans, (worst, minimum, res)


def stats(pred, ref):
    y, j = pred
    f0, g = ref(0.)
    observed = ref(TRUE)[0]
    dot = j @ g
    cosine = dot / (np.linalg.norm(j) * np.linalg.norm(g))
    bias = j @ (f0 - y) / (j @ j)
    update = j @ (observed - y) / (j @ j)
    # Same absolute step for both update directions, to separate sign from overshoot.
    def loss(t):
        return np.mean((ref(t)[0] - observed)**2) / 2
    return dict(dot=dot, cosine=cosine, opposite=sum(j * g < 0),
                weakest_pred=min(abs(j)), weakest_true=min(abs(g)),
                bias=bias, update=update, loss0=loss(0.), loss_step=loss(update),
                loss_small=loss(.001 * H * np.sign(update)),
                model_small=np.mean((y + .001 * H * np.sign(update) * j - observed)**2) / 2,
                model0=np.mean((y - observed)**2) / 2)


def main():
    rows = []
    for angle in ANGLES:
        c, _ = trig(angle)
        cache = {n: discrete(angle, n) for n in ORDERS}
        for name in MATERIAL:
            _, ku, kv, _, _ = waves(name)
            band = max(abs(ku).max() / c, abs(kv).max()) * PIX / np.pi
            pred = exact(name, angle, None, 0.)
            for blur in BLURS:
                ref = lambda t: exact(name, angle, blur, t)
                for label, estimate, checks in [
                    ("oracle", ref(0.), ("", "", "")),
                    ("ground", pred, ("", "", "")),
                    *[(f"positive{n}", cache[n][0][name], cache[n][1]) for n in ORDERS]
                ]:
                    d = stats(estimate, ref)
                    rows.append(dict(field=name, angle=angle, image_sigma_h=blur if blur else "matched",
                                     band=band, method=label, **d, worst_condition=checks[0],
                                     min_weight=checks[1], max_residual=checks[2]))
                    if name == "cross" and angle == 60 and blur in (None, .75):
                        print(blur, label, *[f"{d[k]:.10g}" for k in
                              ("cosine", "dot", "opposite", "bias", "update", "loss0", "loss_step", "loss_small")])
                        print(" J", np.round(estimate[1], 10), "I", np.round(estimate[0], 10))
                if name == "cross" and angle == 60 and blur == .75:
                    for n in ORDERS:
                        gl = exact(name, angle, None, 0., n)
                        trial = cache[n][0][name]
                        print("n", n, "GL-ground", np.max(np.abs(np.subtract(gl, pred)), axis=1),
                              "positive-GL", np.max(np.abs(np.subtract(trial, gl)), axis=1))
    assert len(rows) == len(MATERIAL) * len(ANGLES) * len(BLURS) * 4
    for name in MATERIAL:
        for method in ("ground", "positive3", "positive9"):
            for key in ("cosine", "update"):
                print(name, method, key, [(x["angle"], x["image_sigma_h"]) for x in rows
                      if x["field"] == name and x["method"] == method and x[key] < 0])
    print("cross max image band", max(x["band"] for x in rows if x["field"] == "cross"))
    with io.StringIO(newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        assert out.getvalue().encode("ascii") == (HERE / "oblique.csv").read_bytes()
        print("oblique.csv matches", len(rows), "rows")


if __name__ == "__main__":
    main()
