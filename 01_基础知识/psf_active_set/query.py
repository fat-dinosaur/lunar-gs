"""Enclose the two exact finite-window optima for a supplied rational noise budget."""
import argparse
from fractions import Fraction
import json

from branches import (S, RAD, TINY, LARGE, DIR, GROUPS, label, solve, around, equation,
                      candidate_inverse_check, inverse, matrix_norm, need)
from verify import run


def locate(m, h, budget, group):
    """Use only with a group certified by run()."""
    x = Fraction(budget)*S
    need(0 <= x <= LARGE)
    path = group["anchors"]
    k = 0
    for idx, row in enumerate(path[1:-1]):
        if abs(row[0]-x) <= RAD:
            # Slopes are <4 on both sides. The exact junction has uncertainty RAD.
            value = equation(row[1:], h, idx, row[0])[-1][0][0]
            return {"k_candidates": [idx, idx+1], "value": around(value, 50*RAD)}
        if row[0] < x:
            k += 1
    segment = [path[k], *group["cuts"][k], path[k+1]]
    a, b = next((a, b) for a, b in zip(segment, segment[1:]) if a[0] <= x <= b[0])
    # Solve at a rounded parameter; account for the exact input in the residual.
    e = round(x)
    seed = [u+(v-u)*(e-a[0])//(b[0]-a[0]) for u, v in zip(a[1:], b[1:], strict=True)]
    r = solve(m, h, k, e, seed=seed)[1:]
    f, jac, _, _, scores = equation(r, h, k, e)
    aux = inverse(jac)
    need(max(map(abs, f))+4*abs(x-e) <= 2*TINY)
    need(matrix_norm(aux) < 1000*S and candidate_inverse_check(jac, aux) <= TINY*S)
    # The RAD box for the true input lies inside the already verified parametric box.
    need(all(abs(y-(u+v)//2)+RAD < 3*abs(v-u)//5+20*RAD
             for y, u, v in zip(r, a[1:], b[1:], strict=True)))
    _, _, _, magnitudes, _ = equation(r, h, k, e)
    return {"k": k, "value": around(scores[0][0], 40*RAD),
            "right_knots": [around(t, RAD) for t in r],
            "abs_y_minus_z": [around(t, 40*RAD) for t, _ in magnitudes]}


def validated():
    data = json.loads((DIR/"anchors.json").read_text(encoding="utf-8"))
    need(run(data) == json.loads((DIR/"summary.json").read_text(encoding="utf-8")))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", required=True, help="decimal or rational number in [0,1/1024]")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    budget = Fraction(args.epsilon)
    if not 0 <= budget <= Fraction(1, 1024):
        parser.error("outside [0,1/1024]")
    data = validated()
    report = {}
    for m, h in GROUPS:
        name = label(m, h)
        record = locate(m, h, budget, data[name])
        if not args.details:
            record.pop("right_knots", None)
            record.pop("abs_y_minus_z", None)
        report[name] = record
    print(json.dumps(report, indent=2))
