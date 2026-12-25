"""Scalar replay of the four-view certificate. No LP call or budget.py imports."""

import json
from g13 import HERE, run, np, norm, unit, at, tr, native

SPEED = 0.00076
ACCEL = 0.0285
ANGLE = 0.00022
H, C = 1.0, 10.0
L = 2.0e-5


def derivative(poly):
    # Bernstein hull of each quadratic derivative.
    a, b, c, _ = poly.c
    h = np.diff(poly.x)[:, None]
    return norm(np.vstack([c, c + b * h, c + 2 * b * h + 3 * a * h * h]), axis=1).max()


def proof(s, packet):
    cams = s["cams"]
    n = len(s["X"])
    hcoef = np.zeros(n)
    trans = np.zeros((3, 3))
    delta = np.zeros((3, n))
    ray = s["cams"][0].bundle(s["u"][0])[1]
    ray = ray / ray[:, 2:3]
    source = []
    for cam, uv in zip(cams[1:], s["u"][1:]):
        sample, line = uv.T
        assert max(abs(line - cam.seed)) < 97
        q, R, _, _ = cam.pose(line)
        a = (sample + 1 - cam.cam.bore) * cam.cam.pitch
        beta = np.arctan2(a / (1 + cam.cam.k * a * a), cam.cam.f)
        assert cam.cam.pitch < 0 and cam.cam.k > 0
        e = np.column_stack((np.zeros(n), -np.cos(beta), np.sin(beta)))
        p = s["X"] - q
        D = norm(p, axis=1)
        vmax = derivative(cam.pos)
        rmin = min(D) - vmax - max(norm(ray, axis=1)) * H - C
        assert (
            rmin > 40000
            and np.hypot(
                abs(cam.cam.pitch) / cam.cam.f,
                derivative(cam.rot.interpolator) + vmax / rmin + cam.T * SPEED,
            )
            < L
        )
        source.append((R, beta, e, D, unit(p), (line - line[0]) * cam.T))
    offset = 0.0
    cost = 0.0
    for view, i, j, k, sgn, lam in packet["multipliers"]:
        assert sgn in (-1, 1) and lam >= 0
        A, beta, e, D, p, time = source[view - 1]
        a = time[j] - time[i]
        b = time[k] - time[j]
        assert a > 0 and b > 0
        idx = [i, j, k]
        dt = np.array([-a, 0.0, b])
        c = np.cos(beta[j] - beta[idx])
        t = np.sin(beta[j] - beta[idx])
        w = np.array([b, 0.0, a]) / (a + b)
        w[1] = -(w @ c)
        ang = ANGLE + SPEED * abs(time[j])
        # Loosen the trigonometric terms, increase the roundoff guard.
        bounds = (
            0.5 * ang**2 * abs(w @ t)
            + SPEED * (abs(w @ (c * dt)) + ang * abs(w @ (t * dt)))
            + 0.5 * ACCEL * a * b
        )
        slope = []
        linear = np.zeros(3)
        matrices = []
        mismatch = 0.0
        for z, q in enumerate(idx):
            P = p[q]
            E = A[q] @ e[j]
            r = D[q]
            g = (E - (E @ P) * P) / r
            T = ((E @ P) * (3 * np.outer(P, P) - np.eye(3)) - np.outer(E, P) - np.outer(P, E)) / (
                2 * r * r
            )
            hcoef[q] += lam * sgn * w[z] * (g @ ray[q])
            slope.append(g @ ray[q])
            matrices.append(T)
            mismatch += w[z] * (E @ P - t[z])
            linear -= w[z] * g
            m = norm(ray[q]) * H + C
            bounds += abs(w[z]) * ((m / (r - m)) ** 3 + 1e-12)
        offset += lam * sgn * mismatch
        trans[view - 1] += lam * sgn * linear
        group = sum(x * M for x, M in zip(w, matrices))
        bounds += C * C * norm(group)  # Frobenius upper bound
        z = -2 * matrices[1] @ ray[j] / slope[1]
        eps = norm(z) * C
        assert eps < 0.05
        for l, q in enumerate(idx):
            g = matrices[l] @ ray[q]
            bounds += abs(w[l]) * (H**2 * abs(g @ ray[q]) + C * H * norm(-2 * g - z * slope[l]))
        cost += lam * (bounds + eps * (abs(mismatch) + C * norm(linear))) / (1 - eps)
        delta[view - 1, idx] += lam * abs(w) * L / (1 - eps)
    mu = packet["mu"]
    hcoef[0] += mu
    hcoef[-16:] -= mu / 16.0
    slack = mu * 0.02 + offset - cost - H * sum(abs(hcoef)) - C * sum(norm(trans, axis=1))
    result = dict(
        rows=len(packet["multipliers"]),
        slack=slack,
        peak_px=slack / delta.sum(),
        rms_px=slack / norm(delta) / np.sqrt(delta.size),
    )
    assert result["peak_px"] > 3.0e-5 and result["rms_px"] > 1.5e-5
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    packet = json.loads((HERE / "audit.json").read_text(encoding="utf8"))["geometry"]["0.5"]["four"][
        "envelopes"
    ][-1]
    print(
        json.dumps(
            run(lambda s, k, *_: proof(s, packet) if k == "four" else None, (0.5,)), default=native
        )
    )
