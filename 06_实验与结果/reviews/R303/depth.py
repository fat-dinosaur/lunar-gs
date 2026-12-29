"""R303. Exact enumeration of the discrete synthetic population in PLAN.md."""

import argparse
import csv
from io import StringIO
from itertools import product
from math import erf, exp, fsum, pi, sqrt
from pathlib import Path


DEPTH = tuple(4 + k / 5 for k in range(-2, 3))
SLOPE = (-0.6, 0.0, 0.6)
MASS = (0.25, 0.5, 0.25)
CAMERA = {"oblique": (1.5, -0.45), "mild": (0.2, -0.08)}
READS = tuple(product(range(4), repeat=4))
LAYOUTS = ("plane", "step", "masked")
TEMPLATES = ("G", "P", "U")
METHODS = ("fixed", "pixel", "eye", "joint")
WIDTH = 0.6
BG = 0.08
CONTRAST = 0.84
FILE = Path(__file__).with_name("risk.csv")


def primitive(x, template):
    if template == "G":
        return sqrt(pi / 2) * erf(x / sqrt(2))
    if template == "P":
        return x - (1 - exp(-0.5)) * x**3 / 3
    if template == "U":
        return x
    raise ValueError(template)


def panel(h, b, q, side, layout, template):
    """Inverse map each known pixel endpoint to the finite painted interval."""
    left = 4 * q + side - WIDTH / 2
    right = left + WIDTH
    if layout == "masked":
        right = min(right, 4.75 + 1.5 * q)
    scale = 1 + q * b
    assert scale > 0 and 1.5 < h - abs(b) and h + abs(b) < 6
    u = max(-1.0, (left - q * h) / scale)
    v = min(1.0, (right - q * h) / scale)
    if v <= u:
        return BG
    return BG + CONTRAST * scale * (primitive(v, template) - primitive(u, template)) / WIDTH


def projected_gaussian(h, b, q, side, layout, template):
    """Project the rank-one x,z section of a surface Gaussian, clip in image p."""
    assert template == "G"
    center = q * h
    sigma = sqrt(1 + 2 * q * b + q * q * b * b)
    u = max(side + 4 * q - 0.3, center - sigma)
    v = min(side + 4 * q + 0.3, center + sigma)
    if layout == "masked":
        v = min(v, 4.75 + q * 1.5)
    if v <= u:
        return BG
    d = sqrt(2) * sigma
    mass = erf((v - center) / d) - erf((u - center) / d)
    return BG + CONTRAST * sigma * sqrt(pi / 2) * mass / WIDTH


def pixels(backend, view, layout, template):
    table = tuple(tuple(tuple(backend(h, b, q, sign, layout, template)
                              for q in CAMERA[view] for sign in (-1, 1))
                        for b in SLOPE) for h in DEPTH)
    assert all(BG <= p <= 1 - BG + 1e-14 for row in table for arm in row for p in arm)
    return table


def binomial(p):
    r = 1 - p
    return (r**3, 3 * p * r**2, 3 * p**2 * r, p**3)


def average(values):
    return fsum(m * x for m, x in zip(MASS, values, strict=True))


def scores(table):
    """Depth by observation joint probabilities. Also return b-conditional truth."""
    joint = {key: [] for key in METHODS}
    conditional = [[] for _ in SLOPE]
    for row in table:
        by_slope = tuple(tuple(binomial(p) for p in arm) for arm in row)
        columns = [[] for _ in METHODS]
        given_b = [[] for _ in SLOPE]
        for y in READS:
            p = [tuple(t[r] for t, r in zip(arm, y)) for arm in by_slope]
            left = [a * b for a, b, c, d in p]
            right = [c * d for a, b, c, d in p]
            all_four = [l * r for l, r in zip(left, right)]
            a, b, c, d = map(average, zip(*p))
            values = (all_four[1], a * b * c * d,
                      average(left) * average(right), average(all_four))
            for col, value in zip(columns, values):
                col.append(value / len(DEPTH))
            for col, value in zip(given_b, all_four):
                col.append(value / len(DEPTH))
        for key, col in zip(METHODS, columns):
            joint[key].append(col)
        for out, col in zip(conditional, given_b):
            out.append(col)
    for matrix in (*joint.values(), *conditional):
        assert abs(fsum(map(fsum, matrix)) - 1) < 1e-13
    return joint, conditional


def predict(matrix):
    def decide(column):
        best = max(column)
        return next(i for i, x in enumerate(column) if best - x <= 1e-14)
    return tuple(map(decide, zip(*matrix)))


def risk(truth, start, pred):
    """All probabilities use the full denominator for the indicated stratum."""
    fields = [[] for _ in range(9)]
    for k, row in enumerate(truth):
        for mass, i, j in zip(row, start, pred, strict=True):
            delta = abs(j - k)
            values = (delta != 0, delta / 5, delta >= 2, i < k, i > k, i == k,
                      i < k and j == k, i > k and j == k, i == k and j != k)
            for part, value in zip(fields, values):
                part.append(mass * value)
    result = tuple(map(fsum, fields))
    err, _, _, near, far, ok, save_near, save_far, harm = result
    assert abs(near + far + ok - 1) < 1e-13
    assert abs(err - (near + far - save_near - save_far + harm)) < 1e-13
    return result


def maxdiff(x, y):
    if isinstance(x, (tuple, list)):
        return max(maxdiff(a, b) for a, b in zip(x, y, strict=True))
    return abs(x - y)


def evidence():
    stream = StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(("view", "layout", "truth", "fit", "true_slope", "method", "error",
                  "mae_m", "two_plus", "initial_near", "initial_far", "initial_ok",
                  "recover_near", "recover_far", "damage"))
    pixel_gap = probability_gap = 0
    comparisons = differences = 0
    for view in CAMERA:
        for layout in LAYOUTS:
            population = {}
            fitted = {}
            for template in TEMPLATES:
                table = pixels(panel, view, layout, template)
                exact, strata = scores(table)
                population[template] = (exact["joint"], strata)
                if layout == "step":
                    assert table == pixels(panel, view, "plane", template)
                if template == "G":
                    other = pixels(projected_gaussian, view, layout, template)
                    estimates, _ = scores(other)
                    pixel_gap = max(pixel_gap, maxdiff(table, other))
                    for key in METHODS:
                        gap = maxdiff(exact[key], estimates[key])
                        probability_gap = max(probability_gap, gap)
                        comparisons += len(READS)
                        differences += sum(i != j for i, j in zip(predict(exact[key]),
                                                                   predict(estimates[key])))
                else:
                    estimates = exact
                fitted[template] = {key: predict(mat) for key, mat in estimates.items()}
            if layout == "step":
                unmasked = fitted
            cases = [(layout, fitted)]
            if layout == "masked":
                cases.append(("ignore", unmasked))
            for scene, predictions in cases:
                for template, (truth, strata) in population.items():
                    for fit, choices in predictions.items():
                        parts = [("all", truth)]
                        if scene == "masked" and view == "oblique" and fit == template:
                            parts.extend(zip(SLOPE, strata))
                        for label, matrix in parts:
                            for key, pred in choices.items():
                                nums = risk(matrix, choices["fixed"], pred)
                                out.writerow((view, scene, template, fit, label, key,
                                              *(f"{v:.10f}" for v in nums)))
                        if scene != "ignore" and fit == template:
                            # Bayes optimum for the exact-label loss, up to the tie rule.
                            achieved = risk(truth, choices["fixed"], choices["joint"])[0]
                            optimum = 1 - fsum(map(max, zip(*truth)))
                            assert abs(achieved - optimum) < 3e-12
    print(f"max |pixel gap|={pixel_gap:.3e}, max |joint mass gap|={probability_gap:.3e}")
    print(f"decision differences: {differences}/{comparisons}")
    assert max(pixel_gap, probability_gap) <= 1e-12 and differences == 0
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace the local risk.csv")
    args = parser.parse_args()
    result = evidence()
    if args.write:
        FILE.write_text(result, encoding="utf8", newline="\n")
    else:
        assert result == FILE.read_text(encoding="utf8")
    print(f"{len(result.splitlines()) - 1} risk rows {'written' if args.write else 'verified'}")
