"""事后诊断，不更改 PT05 登记结果。"""

import argparse

import numpy as np

from audit import BASE, EPS, POINTS, SCALES, both, kernel, mesh, optical, table
from projected import predict
from review import read
from scene import Scene, material


def failure_diagnostics():
    sigma = .0075
    for row in read("checks.csv"):
        for ref in ("s", "0"):
            if row["coef_ok_" + ref]:
                continue
            s = Scene(*row["scene"].split("_"), row["mode"])
            q = np.array(POINTS[row["point"]])
            truth = s.truth(q, sigma, EPS * 1j)[int(ref == "0")]
            val = kernel(s, q, sigma)[0][row["method"]]
            e = val - truth
            new = (e.real if row["part"] == "I" else e.imag / EPS) / sigma**2
            pred = row["B_" + ref]
            old = row["Bhat_" + ref]
            yield dict(scene=row["scene"], point=row["point"], mode=row["mode"],
                       method=row["method"], part=row["part"], target=ref, B=pred,
                       Bhat015=old, Bhat0075=new, ratio=(new - pred) / (old - pred))


def matched():
    scene = Scene("persp", "curve", "mixed")
    q = np.array(POINTS["off"])
    for sigma in SCALES:
        target = optical(scene, q, sigma, 11)

        def evaluate(t, spacing):
            xy, area = mesh(scene.hit(q), sigma, spacing)
            return predict(xy, material(xy), q, sigma,
                           lambda x, jets: scene.project(x, t, jets), area=area,
                           blur=.65 * sigma, match_blur=True)

        vals = evaluate(EPS * 1j, 1/6)
        coarse = evaluate(EPS * 1j, 1/4)
        plus, minus = (evaluate(t, 1/6) for t in (5.e-5, -5.e-5))
        for name, val in vals.items():
            row = dict(sigma=sigma, method=name)
            both(row, "I", val)
            both(row, "opt", target)
            both(row, "eopt", val - target)
            both(row, "quad_delta", val - coarse[name])
            row["fd_minus_D"] = (plus[name] - minus[name]) / 1.e-4 - val.imag / EPS
            yield row


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    options = parser.parse_args()
    for filename, rows in (("smaller", list(failure_diagnostics())), ("psf", list(matched()))):
        path = BASE / (filename + ".csv")
        content = table(rows)
        if options.save:
            with path.open("x", newline="", encoding="utf-8") as f:
                f.write(content)
            print(filename, len(rows), "saved")
        else:
            from replay import compare
            compare(path, rows)


if __name__ == "__main__":
    run()
