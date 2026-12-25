"""Additional controls registered after the base run. All fields synthetic."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

import finite
import reference as ref

HERE = Path(__file__).resolve().parent
BASIC = json.loads((HERE/"plan.json").read_bytes())["multi"]
EXTRA = json.loads((HERE/"additional_plan.json").read_bytes())
FIELDS = tuple(ref.trig(EXTRA["affine"][k]) for k in ("h", "c", "g"))
BOXES = BASIC["pixels_pq"]


def grid(step, shift=0.):
    a = np.linspace(-2., 2., 1+round(4./step))
    a[1:-1] += shift
    return a


def physical(s, beta, H, n):
    return np.array([ref.rays(FIELDS, s, beta, box, n, H=H)[0] for box in BOXES])


def trial(s, beta, H, diagonal, step, shifted, n, target, fd=False):
    x, y = (grid(step, shift if shifted else 0.) for shift in (.17, -.11))
    X, Y = np.meshgrid(x, y)
    h, c, g = (field(X, Y) for field in FIELDS)

    def evaluate(delta):
        return finite.render(x, y, h+delta*g, c, finite.Camera(s, beta, H),
                             BOXES, diagonal=diagonal, order=n)

    out = evaluate(0.)
    rate = (out["dh"]*g).sum((1, 2))
    if fd:
        difference = (evaluate(1.e-5)["image"]-evaluate(-1.e-5)["image"])/2.e-5
    for j, (value, slope) in enumerate(target):
        row = dict(s=s, beta=beta, H=H, pixel=j, diagonal=diagonal, pitch=step,
                   shifted=shifted, order=n, value=float(value), rate=float(slope),
                   image_error=float(out["image"][j]-value), rate_error=float(rate[j]-slope))
        if fd:
            row["fd_minus_adjoint"] = float(difference[j]-rate[j])
            row.update(out["diagnostics"][j])
        yield row


def contact():
    x = grid(.5)
    X, Y = np.meshgrid(x, x)
    c = .5+.1*np.sin(.85*X+Y+.33)
    g = .7+.15*np.cos(X-Y)

    def apply(delta):
        return finite.render(x, x, delta*g, c, finite.Camera(0.), BOXES[:1])

    out = apply(0.)
    rate = float((out["dh"][0]*g).sum())
    base = float(out["image"][0])
    tests = []
    for step in EXTRA["contact"]["steps"]:
        left = (base-float(apply(-step)["image"][0]))/step
        right = (float(apply(step)["image"][0])-base)/step
        tests.append(dict(step=step, left=left, right=right,
                          discrepancy=max(abs(left-rate), abs(right-rate))))
    return dict(value=base, rate=rate, slopes=tests)


def peak(items, key):
    return max(abs(r[key]) for r in items)


def generate():
    far, near, refinement = [], [], []
    orders = EXTRA["near"]["orders"]
    for s, beta in BASIC["views"]:
        for H in (30., 4.):
            target = physical(s, beta, H, 32)
            refinement.append(float(np.max(abs(target-physical(s, beta, H, 16)))))
            if H == 30.:
                for step, shifted in ((1., False), (.5, False), (.125, False), (.5, True)):
                    for diagonal in BASIC["diagonal"]:
                        far.extend(trial(s, beta, H, diagonal, step, shifted, 6, target))
            else:
                for n in orders:
                    near.extend(trial(s, beta, H, "up", 1., False, n, target, True))

    edge = contact()
    levels = []
    for n in orders:
        group = [row for row in near if row["order"] == n]
        levels.append(dict(order=n, **{key: peak(group, key) for key in
                                       ("image_error", "rate_error", "fd_minus_adjoint")}))
    summary = dict(reference=max(refinement), far_image=peak(far, "image_error"),
                   far_rate=peak(far, "rate_error"), near=levels)
    criteria = dict(far=len(far) == 64 and max(summary["reference"], summary["far_image"],
                                              summary["far_rate"]) < 1.e-10,
                    near=len(near) == 32 and max(levels[-1]["image_error"], levels[-1]["rate_error"])
                    < 1.e-9 and levels[-1]["fd_minus_adjoint"] < 2.e-7,
                    edge=abs(edge["rate"]) > 1.e-6 and edge["slopes"][-1]["discrepancy"] < 1.e-7)
    names = ["additional_plan.json", "plan.json", "additional.py", "finite.py", "reference.py"]
    signatures = {n: sha256((HERE/n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in names}
    return dict(sources=signatures, criteria=criteria, contact=edge, summary=summary,
                low_order_disagreement=levels[0]["fd_minus_adjoint"] > 1.e-9, far=far, near=near)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = generate()
    for item in ("criteria", "summary", "contact", "low_order_disagreement"):
        print(item, report[item])
    dest = HERE/"additional.json"
    if args.record:
        dest.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif report != json.loads(dest.read_bytes()):
        raise RuntimeError("not a same-environment replay")
    if not all(report["criteria"].values()):
        raise AssertionError("registered check failed")
