"""Synthetic fixed physical support versus an individual shrinking nodal basis."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import finite
import reference

HERE = Path(__file__).resolve().parent
MULTI = json.loads((HERE/"plan.json").read_bytes())["multi"]


def bump(x, y, gradient=False):
    dx, dy = x-.18, y+.09
    a = np.maximum(1.-(dx*dx+dy*dy)/.65**2, 0.)
    if gradient:
        factor = -6.*a*a/.65**2
        return a**3, factor*dx, factor*dy
    return a**3


def local():
    height = reference.trig(MULTI["h"])
    color = reference.trig(MULTI["c"])
    fields = (height, color, bump)
    boxes = MULTI["pixels_pq"]
    records = []
    for s, beta in MULTI["views"]:
        oracle = []
        for box in boxes:
            def response(n, eps=0.):
                return reference.rays(fields, s, beta, box, n, eps)[0]

            slope = response(160)[1]
            fd = (response(96, 1.e-4)[0]-response(96, -1.e-4)[0])/2.e-4
            oracle.append((slope, abs(slope-response(96)[1]), abs(fd-slope)))

        for pitch in MULTI["pitches"]:
            x = np.linspace(-2., 2., round(4./pitch)+1)
            X, Y = np.meshgrid(x, x)
            h, c, g = (field(X, Y) for field in fields)
            single = (X == 0.) & (Y == 0.)
            if single.sum() != 1:
                raise AssertionError("node identity")

            def run(delta):
                return finite.render(x, x, h+delta*single, c, finite.Camera(s, beta), boxes)

            out = run(0.)
            main = (out["dh"]*g).sum((1, 2))
            node = out["dh"][:, single].reshape(-1)
            fd = (run(1.e-5)["image"]-run(-1.e-5)["image"])/2.e-5
            for j, (truth, refinement, check) in enumerate(oracle):
                records.append(dict(s=s, beta=beta, pitch=pitch, box=j,
                                    true_rate=float(truth), refinement=float(refinement),
                                    reference_fd=float(check), rate=float(main[j]),
                                    node=float(node[j]), density=float(node[j]/pitch**2),
                                    node_fd_error=float(abs(fd[j]-node[j]))))
    return records


def summarize(records, original):
    summary = []
    for pitch in MULTI["pitches"]:
        primary = [r for r in original if r["pitch"] == pitch]
        certified = [r for r in primary if abs(r["rate"]) >
                     r["height_rate_bound"]+r["quadrature_height_bound"]]
        wrong = sum(r["rate"]*r["reference"]["rate"] <= 0. for r in certified)
        subset = [r for r in records if r["pitch"] == pitch]
        actual = np.array([r["true_rate"] for r in subset])
        residual = np.array([r["rate"] for r in subset])-actual
        summary.append(dict(pitch=pitch, total=len(primary), certified=len(certified),
                            wrong=wrong, cases=len(subset), relative_l2=float(np.linalg.norm(residual)
                                                                            /np.linalg.norm(actual)),
                            max_error=float(np.max(abs(residual))),
                            max_node=max(abs(r["node"]) for r in subset),
                            max_density=max(abs(r["density"]) for r in subset)))
    order = .5*float(np.log2(summary[-3]["max_error"]/summary[-1]["max_error"]))
    oracle_error = max(max(r["refinement"], r["reference_fd"]) for r in records)
    discrete_error = max(r["node_fd_error"] for r in records)
    ok = (all(s["total"] == 16 and s["cases"] == 8 and s["wrong"] == 0 for s in summary)
          and summary[-1]["relative_l2"] < .02 and order >= 1.65 and oracle_error < 1.e-7
          and discrete_error < 2.e-7)
    return dict(passed=ok, order=order, max_reference_error=oracle_error,
                max_discrete_error=discrete_error, levels=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    files = ["localized_plan.json", "localized.py", "plan.json", "development.json", "finite.py", "reference.py"]
    sources = {n: sha256((HERE/n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in files}
    original = json.loads((HERE/"development.json").read_bytes())["smooth"]["cases"]
    records = local()
    result = summarize(records, original)
    print(result)
    report = dict(sources=sources, summary=result, records=records)
    path = HERE/"localized.json"
    if args.record:
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif report != json.loads(path.read_bytes()):
        raise RuntimeError("not a same-environment replay")
    if not result["passed"]:
        raise AssertionError("registered check failed")
