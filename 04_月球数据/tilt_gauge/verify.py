"""Independent roots, exact tilt counterexample, Jacobians and archive checks."""
import json
import numpy as np
from scipy.optimize import brentq

from audit import HERE, MODELS, basis, encode, finite, grid, run
from bounds import linear_bound, run as supplement
from gauge import (ANGLE, RATE, RAD, cameras, designs, differential, norm, project,
                   require, singular, spin, unit, world)
from repeat_projection import intersect


def independent(c, point, line, origin, coeff):
    """Scalar bracketed solve. Direct knot products and Rodrigues, no vector solver."""
    def oriented(v):
        j = np.searchsorted(c.knots, v)
        x = np.r_[1., point-c._p0]
        a = c._m[:, :, j-1] @ x
        b = c._m[:, :, j] @ x
        f = (v-c.knots[j-1])/(c.knots[j]-c.knots[j-1])
        q = (1.-f)*a+f*b
        w = -(coeff[:3]+(v-origin)*c.seconds*coeff[3:])*RAD
        t = norm(w)
        return (q + np.sinc(t/np.pi)*np.cross(w, q) +
                .5*np.sinc(.5*t/np.pi)**2*np.cross(w, np.cross(w, q)))

    v = brentq(lambda z: oriented(z)[0], line-16., line+16., xtol=1.e-11)
    _, y, z = oriented(v)
    u = brentq(lambda s: s/(1.+c.k*s*s)-c.f*y/z, -25., 25.)/c.pitch+c.bore-1.
    return np.array([u, v])


def algebra(pair, en, rel):
    _, _, j1, j2, w, d = basis(pair, en, 0.)
    o = np.arange(24, len(en), 85)
    least = 1.e6
    for i in o:
        a = j2[i, :, :2]
        x = rel[:85]
        uv = x @ a.T
        y = d[i, :, None]*(.01*x[:, None, :])
        for name, cols in designs(uv, np.zeros((85, 2, 3)), 1.).items():
            if name in ("shift", "rigid", "line", "affine"):
                sv = singular(cols, y)
                require((sv < 1.e-10).sum() == dict(shift=0, rigid=0, line=1, affine=2)[name],
                        "incorrect affine-camera nullity")
        for s in (.01*unit(a[1]), np.array([.01, 0.])):
            q = x+(x@s)[:, None]*w[i]
            f = np.outer(d[i], s @ np.linalg.inv(a))/(1.+s@w[i])
            require(norm((q @ a.T) @ f.T-(x@s)[:, None]*d[i]) < 1.e-12, "finite slope")
        # S coefficient of height at the centre, µrad/m. Use the inverse 2x2
        # angular block, fixing omega_z=0. Its first row is independent of z roll.
        ang = differential(pair[1], world(en[i:i+1], 0.), project(pair[1], en[i:i+1], 0.))[1][0]
        least = min(least, abs(np.linalg.solve(ang[:, :2], d[i])[0]))
    require(least > 1., "angular rank assumption")
    return least


def tests(pair):
    c1, c2 = pair
    rel, en = grid(128)
    least = algebra(pair, en, rel)
    uv1, uv2, j1, j2, w, d = basis(pair, en, 0.)
    take = np.arange(24, len(en), 85)
    q = en[take]
    step = .002
    jerr = []
    for c, uv, expected in ((c1, uv1, j1), (c2, uv2, j2)):
        require(np.min(abs(c.knots[:, None]-uv[take, 1])) > .01, "derivative too close to knot")
        for delta, col in zip(step*np.eye(3), expected[take].transpose(2, 0, 1)):
            def at(a):
                return project(c, q+a[:2], a[2])
            jerr.append(abs((at(delta)-at(-delta))/(2*step)-col).max())
    require(max(jerr) < 5.e-6, "chart derivative")
    uv, p = uv2[take], world(q, 0.)
    ang = differential(c2, p, uv)[1]
    aerr = []
    for delta, col in zip(.02*np.eye(3), ang.transpose(2, 0, 1)):
        def at_spin(a):
            return spin(c2, p, uv, uv[7, 1], np.r_[a, 0., 0., 0.])
        aerr.append(abs((at_spin(delta)-at_spin(-delta))/.04-col).max())
    require(max(aerr) < 2.e-7, "active rotation derivative")
    _, target, _, error, flat, _ = finite(pair, en, 0., np.zeros(len(en)))
    require((norm(flat-target) == 0.) & (error == 0.), "zero slope")
    step = .002
    def disp(h):
        _, t, _, _, b, _ = finite(pair, q, 0., h)
        return t-b
    derr = norm((disp(step)-disp(-step))/(2*step)-d[take]).max()
    require(derr < 5.e-6, "correspondence derivative")
    l = unit(j2[take[7], 1, :2])
    q1, target, new, _, flat, p = finite(pair, en, 0., rel @ (.01*l))
    back, ok = intersect(c1, *q1.T, 0.)
    inv = norm(back-p).max()
    require(ok & (inv < 5.e-5), "independent inverse disagreement")
    test = np.arange(7*85, 8*85)
    # Arbitrary nonzero angle and slope, not least-squares outputs.
    a = np.array([-3., 1.5, 2., 115., -95., 55.])
    org = flat[test[24], 1]
    est = spin(c2, p[test], flat[test], org, a)
    ref = [independent(c2, point, line, org, a) for point, line in zip(p[test], flat[test, 1])]
    root = norm(est-ref).max()
    require(root < 1.e-8, "bracketed independent line root")
    require(linear_bound(c2, p[test], est) == 0., "excluded a feasible rotation")
    print("min |S| µrad/m, J px/m, rotation px/µrad, d px/m, inverse m, root px")
    print(least, max(jerr), max(aerr), derr, inv, root)


def extra_checks(pair, cases):
    """Post hoc rejection checks, not a new fit from the interleaved points."""
    rigid_min, joint_min, guard = np.inf, np.inf, np.inf
    for width in (128, 64, 32, 16):
        rel, en = grid(width)
        _, _, _, j, _, _ = basis(pair, en, 0.)
        n = unit(j[7*85+24, 1, :2])
        for tag, normal in zip(("E", "N", "L", "C"), ([1., 0.], [0., 1.], n, [-n[1], n[0]])):
            _, target, _, _, flat, p = finite(pair, en, 0., rel @ (.01*np.array(normal)))
            # Any planar isometry preserves distances. Four fixed corners suffice.
            def distances(uv):
                a = uv.reshape(15, 85, 2)[:, [0, 6, 42, 48]]
                return norm(a[:, :, None, :]-a[:, None, :, :])
            lb = .5*abs(distances(target)-distances(flat)).max(axis=(1, 2))
            rigid_min = min(rigid_min, lb.min())
            if tag in ("L", "N"):
                a = np.column_stack((np.ones(len(flat)), flat-flat.mean(axis=0)))
                b = target-flat
                x = np.linalg.lstsq(a, b, rcond=None)[0]
                joint_min = min(joint_min, np.sqrt(np.mean(norm(b-a @ x)**2)))
            rows = cases[f"0/{width}/local/{tag}"]
            for i, row in enumerate(rows):
                ix = slice(85*i, 85*(i+1))
                bound = linear_bound(pair[1], p[ix][[0, 6, 24, 42, 48]], target[ix][[0, 6, 24, 42, 48]])
                guard = min(guard, row["models"]["drift"]["peak"]-bound)
    require(guard >= 0., "local witness violates a lower bound")
    print("minimum local rigid lower bound / joint reset N,L affine RMS lower bound / min witness gap")
    print(rigid_min, joint_min, guard)


def replay(pair):
    result, cases = run(pair)
    extra_checks(pair, cases)
    more = supplement(pair)
    for path, payload in (("summary.json", result), ("supplement.json", more)):
        require((HERE/path).read_text(encoding="utf-8") == encode(payload), path)
    count, least = 0, {name: 10. for name in MODELS}
    for key, records in cases.items():
        h0, width, group, axis = key.split("/")
        for row in records:
            count += 1
            for name, m in row["models"].items():
                least[name] = min(least[name], m["sv"][1])
                require(m["peak"] >= m["rms"]-1.e-10, "RMS")
                if name in ("drift", "spin"):
                    require(m["size"]*m["scale"] <= ANGLE+1.e-9, "angle budget")
                    require(m["rate"]*m["scale"] <= RATE+1.e-9, "rate budget")
                else:
                    require(m["size"]*m["scale"] <= 2.+1.e-9, "translation budget")
                    require(m["rate"]*m["scale"] <= .02+1.e-9, "gradient budget")
        if h0 == "0":
            lb = more["lower"][f"{width}/{axis}/{group}"]
            peaks = [r["models"]["drift"]["peak"] for r in records]
            require((lb[0] <= min(peaks) and lb[1] <= max(peaks)) if group == "local"
                    else lb <= peaks[0], "linear lower bound")
    require(count == 332, "missing geometric case")
    print("checked", count, "groups x", len(MODELS), "models; minimum second sensitivities")
    print(json.dumps(least))


if __name__ == "__main__":
    pair = cameras()
    tests(pair)
    replay(pair)
