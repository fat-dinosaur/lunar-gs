"""Independent checks for R158. Run on a single CPU thread via the recorded command."""
from run import HERE, np, predict, scenes, discrete_proof
from fixtures import LAWS, material, hit, directions, response, coefficients, grid, norm
from illumination_rank import margin, responses, components
from repeat import repeat_floor
from scipy.optimize import minimize_scalar, lsq_linear
import csv

close = np.testing.assert_allclose


def exact():
    # One-dimensional ray models, nonzero y=1 RMS, |A|=1.
    a = np.array([-1., 1.])
    for factor, k, eta, gamma, H in ((0., 1., 1., 2., .5), (1., 1., 0., 1., .2),
                                     (2., 1., 0., 0., 0.), (3., 1., 0., 0., 0.),
                                     (-2., 0., 0., 0., 0.)):
        p = margin(a, a, factor*a)
        close([p.S, p.H, p.kappa, p.eta, p.gamma3], [1., H, k, eta, gamma], atol=3.e-12)
    p = margin(a, -a, 0.*a)
    assert p.H == p.S == p.depth_m == p.action_m == 0.
    # An interval of explanations with incompatible depths can have full support S.
    r = margin(a, .25*a, .75*a)
    assert r.H < 1.e-12 and r.S > .99
    # Invariance to simultaneous positive scaling of observation and tangent.
    b = np.array([-1., 2., -1., 0.])
    a = np.array([1., .3, -.8, -.5])
    y = a+.37*b
    p, q = margin(y, a, b), margin(y*3., a*3., b*3.)
    close([p.depth_m, p.H, p.S], [q.depth_m, q.H/3, q.S/3], atol=1.e-12)
    close(p.depth_m, 1.)
    print("analytic toy checks passed")


def dual(y, a, b, e):
    # Independent epigraph dual. Each of 16 generators stacks two vertex choices.
    # Only QR compresses the ambient dimension. There is no box-face enumeration here.
    y, a, b, e = (np.linalg.qr(np.column_stack((y, a, b, e)), mode="r")/np.sqrt(len(y))).T
    cols = np.array([a, a+b, a+e, a+b+e]).T
    def loss(matrix, target):
        out = lsq_linear(matrix, target, method="bvls", bounds=(0, np.inf), tol=1.e-14)
        assert out.success
        return norm(out.fun)**2
    def cost(alpha):
        top, bottom = np.sqrt(alpha), np.sqrt(1.-alpha)
        matrix = np.vstack((top*np.repeat(cols, 4, axis=1), 3.*bottom*np.tile(cols, 4)))
        return loss(matrix, np.r_[top*y, bottom*y])
    mx = minimize_scalar(lambda u: -cost(u), bounds=(0., 1.), method="bounded",
                         options={"xatol": 1.e-11})
    assert mx.success
    return np.sqrt(loss(cols, y)), np.sqrt(max(-mx.fun, cost(0.), cost(1.)))


def independent():
    # Compare radii by a second solver on all 16 D10 inputs of group 0 with readout noise.
    errors = []
    for im, geom, info in scenes(0):
        if info["world"] != "D10" or not info["sd"]:
            continue
        p = predict(im, **geom)
        assert p == predict(im, **geom)
        q = predict(im*np.array([.3, 21.])[:, None, None], **geom)
        close([p.depth_m, p.S, p.H], [q.depth_m, q.S, q.H], atol=2.e-10, rtol=1.e-9)
        z = np.log(im)
        yn = z[1]-z[0]
        u, v = np.gradient(.5*(z[0]+z[1]), .5, edge_order=2)
        abc = components(grid(1).reshape(-1, 2), np.stack((v, u), axis=-1).reshape(-1, 2),
                         **geom)
        truth = dual((yn-yn.mean()).ravel(), *abc)
        errors.append(max(abs(np.asarray(truth)-[p.fit, p.radius])))
        assert p.H <= p.S+1.e-12
    assert len(errors) == 16 and max(errors) < 1.e-9
    print("dual vs primal 16 cases max absolute error", max(errors))


def tangent():
    # Implicit ray intersection and exact radiance, independent of tangent construction.
    xy = grid(1).reshape(-1, 2)
    gradient = np.array([.027, -.013])
    width, c = 5., np.array([-.41, .48])
    eps = 1.e-4
    errors = []
    for rot in (False, True):
        s, v = directions(rot)
        a, b, e = components(xy, np.broadcast_to(gradient, xy.shape), width, c, s, v)
        D = s[:, 2]+v[:, 2]
        delta = (np.sqrt(D[0])-np.sqrt(D[1]))/(np.sqrt(D[0])+np.sqrt(D[1]))
        for k in (.15, .5, .85):
            for law in LAWS:
                def image(d):
                    logs = []
                    for sun, obs in zip(s, v):
                        x, slopes = hit(xy, obs, width, c, d)
                        logs.append(x@gradient+np.log(response(slopes, sun, obs, law, k)))
                    return logs[1]-logs[0]
                r = (image(eps)-image(-eps))/(2*eps)
                weights = k/(k+(1-k)*D)
                alpha, beta = {"lambert": (0., 0.), "ls": (1., 0.), "power": (k, 0.),
                               "mixture": (weights[0], (weights[1]-weights[0])/delta)}[law]
                assert 0. <= alpha <= 1. and 0. <= beta <= 1.
                errors.append(np.max(abs(r-r.mean()-(a+alpha*b+beta*e))))
        # Mixture generally lies off the exponent-only line.
        c0, b0, e0 = responses(s, v)
        C = coefficients(s, v, "mixture", .5)
        assert abs(np.linalg.det(np.stack((b0, C[1]-C[0]-c0)))) > 1.e-8
    assert max(errors) < 1.e-9
    print("24 finite-difference checks max absolute error", max(errors))


def repeat():
    # Artificial repeated A2. Never combine the two developer conditions as estimator inputs.
    ss = np.stack([directions(flag)[0][1] for flag in (False, True)])
    v = directions(False)[1][1]
    delta = ss[0, :2]-ss[1, :2]
    direction = delta/norm(delta)
    anchors = np.array([5.*direction, -5.*direction])
    q = anchors[:, None, :]+grid(3)[20, 20]
    bounds = []
    for d in (-.2, .1, .2, 1.5):
        x, slope = hit(q, v, 5., np.zeros(2), d)
        rho = .4*(1.+.6*np.cos(18.*x[..., 1]))
        for law in LAWS:
            im = np.stack([g*(rho*response(slope, s, v, law)).mean(axis=1)
                           for g, s in zip((.87, 1.21), ss)])
            d0 = repeat_floor(im, ss, 5.)
            assert 0. < d0 < abs(d)+1.e-12
            assert np.sign(np.diff(np.log(im[:, 0]/im[:, 1]))[0]) == np.sign(d)
            err = 1.e-4
            perturbed = im+np.array([[1., -1.], [-1., 1.]])*err
            assert repeat_floor(perturbed, ss, 5., abs_error=err) < abs(d)+1.e-12
            bounds.append(d0/abs(d))
    # Symmetric support maps a nonflat pit to identical footprint-averaged responses.
    q = np.array([[[1., 1.], [-1., 1.]], [[3., 0.], [-3., 0.]]])
    v = np.array([0., 0., 1.])
    ss = np.array([[.6, 0., .8], [-.6, 0., .8]])
    _, p = hit(q, v, 5., np.zeros(2), 1.)
    for law in LAWS:
        im = np.stack([response(p, s, v, law).mean(axis=1) for s in ss])
        assert repeat_floor(im, ss, 5.) == 0.
    print("16 common-footprint checks, floor/absolute depth extrema", min(bounds), max(bounds))


def grid_bound():
    # Differentiate the integrated positive linear radiance, not averaged log radiance.
    eps = 1.e-4
    s, v = directions(True)
    for sub in (1, 3):
        q = grid(sub)
        margins, norms, discrepancies = [], [], []
        for g in range(8):
            shape = material.truth(g, "P").shape
            center = np.array([shape.cx, shape.cy])
            w = shape.w
            points = (q-center)/w
            phi = np.exp(-.5*norm(points)**2)
            base = material.texture(g, q[..., 0], q[..., 1])
            grad = np.zeros_like(q)
            for ex, ny, phase in material.spectrum(g):
                grad += (.2/24)*np.cos(ex*q[..., 0]+ny*q[..., 1]+phase)[..., None]*np.array([ex, ny])
            grad /= base[..., None]
            t = base*phi
            pos = np.rint(center/.5).astype(int)
            x, y = np.meshgrid(np.arange(-20, 21)-pos[0], np.arange(-20, 21)-pos[1])
            mask = (abs(y) <= 2) & (abs(x) <= int(np.ceil(2.5*w)))
            W = base.sum(axis=-1)/t.sum(axis=-1)
            assert W[mask].max() <= (3 if sub == 1 else 4)
            for law in LAWS:
                coeff = coefficients(s, v, law)
                da = v[1, :2]/v[1, 2]-v[0, :2]/v[0, 2]
                J = ((points@(coeff[1]-coeff[0])/w-grad@da)*t).sum(axis=-1)/base.sum(axis=-1)
                def log_image(d):
                    result = []
                    for sun, view in zip(s, v):
                        z, p = hit(q, view, w, center, d)
                        rho = material.texture(g, z[..., 0], z[..., 1])
                        result.append(np.log(np.mean(rho*response(p, sun, view, law), axis=-1)))
                    return result[1]-result[0]
                direct = (log_image(eps)-log_image(-eps))/(2*eps)
                discrepancies.append(abs(direct-J).max())
                for sign in (1, -1):
                    select = mask & (sign*x > 0)
                    margins.append(sign*w*(W[select]*J[select]).mean())
                norms.append(J.std())
        assert min(margins) > (.08 if sub == 1 else .03)
        assert min(norms) > (.000929 if sub == 1 else .000261)
        assert max(discrepancies) < 2.e-9
        print("sub, minimum signed moment, min RMS and max derivative difference",
              sub, min(margins), min(norms), max(discrepancies))


def stratified():
    # Post hoc diagnostics of illumination confounding, no new predictions.
    with (HERE/"cases.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1536
    base = [r for r in rows if r["world"] in ("D10", "D20") and float(r["sd"]) and not float(r["offset_m"])]
    for keys in (("group",), ("group", "rotated"), ("group", "rotated", "world"),
                 ("group", "world", "law")):
        buckets = {}
        for r in base:
            buckets.setdefault(tuple(r[k] for k in keys), []).append(r)
        counts = []
        for sub in buckets.values():
            pairs = [(x, y) for x in sub for y in sub if x["hit"] == "1" and y["hit"] == "0"]
            if pairs:
                def value(x, y, k):
                    a, b = float(x[k]), float(y[k])
                    return 1. if a > b else .5 if a == b else 0.
                counts.append([np.mean([value(x, y, k) for x, y in pairs]) for k in ("H", "S")])
        print("strata", keys, len(counts), len(buckets), np.mean(counts, axis=0) if counts else "NA")
    for key in ("hit", "action_hit"):
        print("nominal and rotated", key, [sum(int(r[key]) for r in base if r["rotated"] == t)
                                            for t in ("0", "1")])
    shifted = {int(r["case"]): r for r in rows}
    print("hits gained/lost after offset",
          [sum(r["hit"] == val and shifted[int(r["case"])+1]["hit"] != val for r in base) for val in "01"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    exact()
    independent()
    tangent()
    repeat()
    print(discrete_proof())
    grid_bound()
    stratified()
