"""Replay certificates, then cross-check actual worlds by separate real-space quadrature."""
from fractions import Fraction
from math import isfinite
import json
from pathlib import Path
import importlib.util

from envelope import evaluate, run
from limit import DIR, S, SMALL, LARGE, cases, check, aligned_bound, need

source = Path(__file__).resolve().parents[1]/"psf_optimum"/"check.py"
spec = importlib.util.spec_from_file_location("opposed_audit", source)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def inspect(m, edge, eps, right, row):
    e = eps/S
    r = [v/S for v in right]
    knots = [.5-v for v in reversed(r)]+[.25]+r
    left = (-1)**m
    obs = []
    for j in range(-m, m+1):
        t = float(Fraction(row["magnitudes"][abs(j)][0]))
        obs.append(.5+.5*((-1)**j)*t)
    frames = [obs, [1-x for x in obs]]
    deviations = []
    for shift in (.5, -.5):
        t, s = (knots, left) if shift > 0 else ([v-.5 for v in knots], -left)
        for offset, frame in zip((0, shift), frames, strict=True):
            deviations.extend(abs(audit.forward(t, s, j+offset)-value)
                              for j, value in enumerate(frame, -m))
    margins = [abs(a-b) for f in frames for a, b in zip(f, f[1:])]
    if not edge:
        margins += [abs(a-b) for a, b in zip(*frames, strict=True)]
    err = max(abs(min(margins)-float(row["value"][0])), abs(max(deviations)-e))
    need(all(isfinite(x) for x in deviations) and err < 2e-12)
    return err


def main():
    _, tables = run()
    need(tables == json.loads((DIR/"envelope.json").read_text(encoding="utf-8")))
    roots = json.loads((DIR/"roots.json").read_text(encoding="utf-8"))
    rows = json.loads((DIR/"results.json").read_text(encoding="utf-8"))
    errors, rejected = [], 0
    barriers = {m: aligned_bound(m) for m in (4, 8)}
    for key, (m, edge, k, eps) in cases():
        errors.append(inspect(m, edge, eps, roots[key], rows[key]))
        altered = roots[key][:]
        altered[0] += S//10**8
        try:
            check(m, edge, k, eps, altered, barriers[m])
        except ArithmeticError:
            rejected += 1
        else:
            raise ArithmeticError("accepted displaced knot")
    for table in tables.values():
        for eps in (0, Fraction(SMALL, S), Fraction(1, 4096), Fraction(LARGE, S)):
            evaluate(table, eps)
    print(f"certificates: {sum(len(t['knots']) for t in tables.values())}, "
          f"replayed budgets: {len(errors)}, max display and quadrature error: {max(errors):.3g}, "
          f"rejected altered roots: {rejected}")


if __name__ == "__main__":
    main()
