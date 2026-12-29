"""R337. Geometric and gradient checks. Only the smoke texture or analytic inputs."""
from pathlib import Path
import sys
from math import exp, sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ellipsoid import (ARMS, CX, CY, F, GRID, CUTOFF, LIMIT, Field, np, require,
                       scene, t, tensor)


def pair(x, z, color, arm):
    a = .68
    keys = {"C": z-10, "P": (x+z)/2-10,
            "F2": (x+z)/2-sqrt(2-(x-z)**2/4)-(10-sqrt(2))}
    b = .68*exp(-.5*(x-z)**2/(1+(x/z)**2+.3*(z/96)**2))
    require(b > CUTOFF and all(abs(v) > 1e-4 for v in keys.values()), "unstable example")
    before = keys[arm] < 0
    return (b*color+(1-b)*a if before else a+(1-a)*b*color), before


def examples():
    for bad, x, z0, z, col in (("C", 9., 9.7, 10.3, .34), ("P", 9., 11.5, 10.9, .70),
                               ("F2", 10.5, 8.5, 7.9, .34)):
        target = pair(x, z0, col, "C")[0]
        h = 1e-5
        out = []
        for arm in ("C", "P", "F2"):
            truth, first = pair(x, z0, col, arm)
            pred, current = pair(x, z, col, arm)
            right, plus = pair(x, z+h, col, arm)
            left, minus = pair(x, z-h, col, arm)
            require(truth == target and current == plus == minus, "event at probe")
            grad = (pred-target)*(right-left)/(2*h)
            require((first != current) == (arm == bad) == (grad*(z-z0) < 0), "direction")
            out.append(grad)
        print(bad, "target", target, "gradients", *out)


def bounds():
    bound = np.zeros((2, 2))
    for amp in (-.6, 0., .6, 1.2, 1.8):
        z0 = scene.surface(*GRID, amp)
        for eye in range(2):
            for j, (u, c) in enumerate(zip(GRID, (CX, CY))):
                offset = 32*eye if not j else 0
                g = (u-c)*z0-30*offset
                for z in (z0-LIMIT, z0+LIMIT):
                    drift = abs(c+g/z-u+offset)
                    var = .3+(z0/z)**2*(.7**2+.32**2*(g/(F*z))**2)
                    width = drift + np.sqrt(2*np.log(.68/CUTOFF)*var)
                    bound[eye, j] = max(bound[eye, j], width.max())
    print("support", bound.tolist())
    require((bound[:, 0] < 6).all() and (bound[:, 1] < 5).all(), "stencil")


def ray():
    # Independent scalar reference, conventional explicit 2x2 screen inverse.
    m = Field(scene.surface(*GRID, .6), tensor(scene.stereo(41000, 0.)))
    u, v = GRID
    m.color = tensor(((u+2*v) % 7/6).ravel())[m.i]
    n = 44*44+22*44+22
    z = m.z0.clone().requires_grad_()
    pos = 48*128+79
    ref = [(.5238401028380937, 30.584891911392848), (.4766932685471799, 30.588310024776256),
           (.1293876013679791, 30.596491176439358), (.5503598235371431, 30.591711682818637),
           (.46879647367761124, 30.59407702062879), (.12121966449268104, 30.59679995181998)]
    for arm, (color, depth) in zip(("C", "P", "F2", "HC", "HP", "HF2"), ref, strict=True):
        pred, state, order, w = m.render(z, arm)
        got = (w[n]*state[2][n, order[1][n]]).sum()/w[n].sum()
        require(abs(float(pred[n].detach())-color) < 1e-12 and
                abs(float(got.detach())-depth) < 1e-11, "scalar ray")
        require(int(order[0][n].sum()) == (7 if arm.startswith("H") else 26), "support")
        grad, = t.autograd.grad(pred[n], z)
        with t.no_grad():
            def at(delta, fixed):
                q = z.clone()
                q[pos] += delta
                st = m.state(q)
                o = order if fixed else m.order(st, arm)
                return float(m.compose(st, o)[0][n])
            fd = (at(1e-5, True)-at(-1e-5, True))/2e-5
            require(abs(fd-grad[pos].item()) < 1e-8, "fixed-order derivative")
            if arm == "C":
                print("two sides", at(1e-9, False), at(-1e-9, False))
            print(arm, color, depth, grad[pos].item(), fd)
    # Reinsert every active root in the full 3-D precision quadratic.
    with t.no_grad():
        a, on, h, p, miss = state
        hit = on & (miss <= 4)
        front = p-m.sigma*(4-miss).clamp_min(0).sqrt()
        require(bool((front[on] > 0).all()), "behind camera")
        distance = ((m.gx-front*m.rx)**2 + (m.gy-front*m.ry)**2 +
                    ((h-front)*F*.7/.32)**2)/m.s2
        require(float((distance[hit]-4.).abs().max()) < 1e-9, "first root")
        # Reparameterization by length along a normalized ray.
        norm = (1+(m.rx**2+m.ry**2)/F**2).sqrt()
        unit_peak = ((m.gx*m.rx+m.gy*m.ry+h*(F*.7/.32)**2)/norm)/(m.w/norm**2)
        require(float((unit_peak[on]-(norm*p)[on]).abs().max()) < 1e-10, "length")
        require(bool((p[on] > 0).all()), "mode")
    # One surviving splat gives the same color and derivative under all keys.
    def isolated(arm):
        s = m.state(z)
        active = t.zeros_like(s[1])
        active[n] = m.i[n] == pos
        require(int(active.sum()) == 1 and bool((s[-1][active] < 4).all()), "single")
        s = (s[0], active, *s[2:])
        y = m.compose(s, m.order(s, arm))[0][n]
        return float(y.detach()), float(t.autograd.grad(y, z)[0][pos])
    require(len({isolated(arm) for arm in ARMS}) == 1, "same order")


if __name__ == "__main__":
    examples()
    bounds()
    ray()
    print("passed")
