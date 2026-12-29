"""Deterministic CPU checks for R237. No data files, GPU or random draws."""
import os

for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

OUT = Path(__file__).resolve().parent
PI, GAMMA, D, S, SIGMA = math.pi, 1.25, 16.0, 0.2, 0.65
C, AMP, STEP = 0.5, 0.35, 1e-5
FREQUENCIES = (0.125, 0.25, 1.0, 2.0, 4.0)
PHASES = (0.0, PI/4, PI/2)


def observations(k, n, phi, per):
    """Nested real-space quadrature, optical kernel in each sensor's native units."""
    u = ((np.arange(n*per) + 0.5) / (n*per) * 2 - 1) * (PI*n/k)
    v = GAMMA*u - D
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    nodes, weights = nodes * math.sqrt(2), weights / math.sqrt(PI)

    def eye(pos, slope, offset):
        result = np.zeros_like(pos)
        for t, w in zip(nodes, weights):
            mapped = (pos - SIGMA*t + offset)/slope
            samples = C + AMP*np.cos(k*(mapped[:, None] - S*nodes) + phi)
            result += w*(samples @ weights)
        return result

    return k*u, k*(v + D)/GAMMA, eye(u, 1, 0), eye(v, GAMMA, D)


def amplitudes(k):
    """Analytical targets only, never used to render the data."""
    return tuple(AMP*math.exp(-0.5*k*k*(S*S+(SIGMA/g)**2)) for g in (1, GAMMA))


def design(angle):
    return np.column_stack((np.ones_like(angle), np.cos(angle), np.sin(angle)))


def fit_error(X, y):
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return X @ coef - y


def phase_checks(k):
    phi = PI/4
    x, z, yl, yr = observations(k, 1, phi, 2048)
    a, b = amplitudes(k)
    # Extract the true template and channel gains from clean image fits.
    left = np.linalg.lstsq(design(x), yl, rcond=None)[0]
    right = np.linalg.lstsq(design(z), yr, rcond=None)[0]
    gains = np.array([np.linalg.norm(c[1:]) for c in (left, right)])
    amp_error = max(abs(gains - (a, b)))
    rho = b/a
    for theta in (0.4, 1.1):
        for model, w in (("joint", 0.5), ("joint", 0.3), ("amplitude", 0.5)):
            def objective(t, fixed):
                blocks = []
                targets = []
                for angle, weight, gain, observed in (
                    (x, w, gains[0], yl), (z+t, 1-w, gains[1], yr)
                ):
                    B = design(angle + phi)
                    B[:, 1:] *= gain
                    if model == "amplitude":
                        B = B[:, :2]
                    blocks.append(math.sqrt(weight)*B)
                    targets.append(math.sqrt(weight)*observed)
                X, y = np.vstack(blocks), np.concatenate(targets)
                diff = C*X[:, 0] + X[:, 1] - y if fixed else fit_error(X, y)
                return float(diff @ diff / len(x))

            g, ref = [(objective(theta+STEP, f)-objective(theta-STEP, f))/(2*STEP)
                      for f in (False, True)]
            target = (w if model == "joint" else w+(1-w)*rho**2*math.cos(theta))
            target /= w + (1-w)*rho**2
            yield dict(k=k, theta=theta, model=model, left_weight=w,
                       amp_error=amp_error, grad_ref=ref, grad_fitted=g, ratio=g/ref,
                       predicted_ratio=target, ratio_error=abs(g/ref-target),
                       ref_error=abs(ref-(1-w)*b*b*math.sin(theta)))


def scale_fit(k, n, phi, per):
    x, z, yl, yr = observations(k, n, phi, per)
    # Common positive gain absorbed by the two free harmonic coefficients.
    left, y = design(x), np.concatenate((yl, yr))

    def loss(mu):
        X = np.vstack((left, design((1+mu)*z)))
        err = fit_error(X, y)
        return float(err @ err / len(err))

    grid = np.linspace(-0.1, 0.1, 81)
    values = np.array([loss(mu) for mu in grid])
    valleys = np.where((values[1:-1] <= values[:-2]) &
                       (values[1:-1] <= values[2:]))[0] + 1
    candidates = [(values[0], grid[0]), (values[-1], grid[-1])]
    for i in valleys:
        opt = minimize_scalar(loss, bounds=(grid[i-1], grid[i+1]),
                              method="bounded", options={"xatol": 1e-12})
        if not opt.success:
            raise RuntimeError(opt.message)
        candidates.append((opt.fun, opt.x))
    best, mu = min(candidates)
    slope_change = GAMMA/(1+mu)-GAMMA
    derivative = (loss(STEP)-loss(-STEP))/(2*STEP)
    return dict(loss=values[len(grid)//2], derivative=derivative, mu=mu,
                delta_gamma=slope_change, best=best,
                boundary=int(abs(mu) == 0.1), interior_valleys=len(valleys),
                raw_mse=float(np.mean((yl-yr)**2)))


def scale_checks():
    for k in FREQUENCIES:
        a, b = amplitudes(k)
        for n in (1, 2):
            for j, phi in enumerate(PHASES):
                coarse, fine = (scale_fit(k, n, phi, per) for per in (2048, 4096))
                pred_loss = (a-b)**2/8
                pred_deriv = (a*a-b*b)*math.cos(2*phi)/16
                H = (PI*n)**2/6 - math.cos(2*phi)/2 - 5/16
                delta_lo = -GAMMA*(b/a-1)*math.cos(2*phi)/(8*H)
                yield dict(k=k, n=n, quarter_pi=j, **fine,
                           coarse_mu=coarse["mu"], coarse_boundary=coarse["boundary"],
                           coarse_valleys=coarse["interior_valleys"], gamma_linear=delta_lo,
                           mu_grid_diff=abs(coarse["mu"]-fine["mu"]),
                           gamma_grid_diff=abs(coarse["delta_gamma"]-fine["delta_gamma"]),
                           loss_error=max(abs(r["loss"]-pred_loss) for r in (coarse, fine)),
                           raw_error=max(abs(r["raw_mse"]-4*pred_loss) for r in (coarse, fine)),
                           derivative_error=max(abs(r["derivative"]-pred_deriv)
                                                for r in (coarse, fine)))


def frequency_checks(rows):
    index = {(r["k"], r["n"], r["quarter_pi"]): r for r in rows}
    for k in (0.125, 1, 2):
        for n in (1, 2):
            for j in range(3):
                lo = index[k, 1, j]
                hi = index[2*k, n, j]
                drift = lo["delta_gamma"]
                yield dict(k_start=k, n_end=n, quarter_pi=j,
                           loss_ratio=hi["loss"]/lo["loss"],
                           gamma_ratio=(hi["delta_gamma"]/drift if abs(drift) >= 1e-6
                                        else "NA"),
                           boundary=int(lo["boundary"] or hi["boundary"]))


def joint_checks():
    t = np.arange(2048)*(2*PI/2048)
    for eta in (0.1, 1.0):
        theta, x, y = 0.1, 1.0, 0.0
        for step in range(1, 51):
            cl, sl = np.cos(t), np.sin(t)
            cr, sr = np.cos(t+theta), np.sin(t+theta)
            el = x*cl-y*sl-cl
            er = x*cr-y*sr-cl
            gx = np.mean(el*cl + er*cr)
            gy = -np.mean(el*sl + er*sr)
            gt = np.mean(er*(-x*sr - y*cr))
            x, y, theta = x-eta*gx, y-eta*gy, theta-0.5*gt
            if step in (1, 2, 10, 20, 50):
                yield dict(color_step=eta, step=step, theta_abs=abs(theta), x=x, y=y)


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(rows[0])
    for row in rows:
        writer.writerow(format(v, ".13g") if isinstance(v, (float, np.floating)) else v
                        for v in row.values())
    return buf.getvalue().encode("utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write or replace local CSV")
    args = parser.parse_args()
    phase = [r for k in (1, 2) for r in phase_checks(k)]
    scale, joint = list(scale_checks()), list(joint_checks())
    freq = list(frequency_checks(scale))
    failures = []
    for name, rows in (("phase", phase), ("scale", scale), ("doubled", freq),
                       ("joint", joint)):
        body, path = csv_bytes(rows), OUT/(name+".csv")
        print(name, len(rows))
        if args.write:
            path.write_bytes(body)
        elif path.read_text(encoding="utf8") != body.decode("utf8"):
            failures.append(name + " CSV differs")
    for rows, cols, limit in (
        (phase, ("amp_error",), 1e-10),
        (phase, ("ratio_error", "ref_error"), 1e-6),
        (scale, ("loss_error", "raw_error"), 1e-10),
        (scale, ("derivative_error",), 1e-6),
        (scale, ("mu_grid_diff", "gamma_grid_diff"), 1e-5)
    ):
        for key in cols:
            worst = max(r[key] for r in rows)
            print(key, format(worst, ".6g"))
            if not all(r[key] <= limit for r in rows):
                failures.append(key)
    print("scale boundary / multiple interior valleys",
          sum(r["boundary"] for r in scale), sum(r["interior_valleys"] > 1 for r in scale))
    abs_err = {(r["color_step"], r["step"]):r["theta_abs"] for r in joint}
    print("smaller phase error at higher color step",
          [s for s in (1, 2, 10, 20, 50) if abs_err[1.0, s] < abs_err[0.1, s]])
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
