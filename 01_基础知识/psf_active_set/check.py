"""Compare the full proof with 52 earlier enclosures and challenge the switch logic."""
from copy import deepcopy
from fractions import Fraction as F
import json

from query import validated, locate
from branches import S, RAD, GROUPS, label, validate_anchor, need, DIR


def main():
    data = validated()
    old = json.loads((DIR.parent/"psf_noise_limit"/"envelope.json").read_text(encoding="utf-8"))
    matches = changes = rejects = 0
    for m, h in GROUPS:
        name, group = label(m, h), data[label(m, h)]
        for x, k, lo, hi, *_ in old[name]["knots"]:
            q = locate(m, h, F(x)/S, group)
            a, b = map(F, q["value"])
            need(q["k"] == k and a <= F(hi) and F(lo) <= b)
            matches += 1
        for j, row in enumerate(group["anchors"][1:-1]):
            e = row[0]
            near = locate(m, h, F(e, S), group)
            need(near["k_candidates"] == [j, j+1])
            for delta, expected in ((-2*RAD, j), (2*RAD, j+1)):
                need(locate(m, h, F(e+delta, S), group)["k"] == expected)
            changes += 1
            changed = deepcopy(row)
            changed[0] += S//10**10
            try:
                validate_anchor(m, h, j, changed, True)
            except ArithmeticError:
                rejects += 1
            else:
                raise ArithmeticError("false junction accepted")
    print(f"old knots matched {matches}, switches challenged {changes}, altered budgets rejected {rejects}")


if __name__ == "__main__":
    main()
