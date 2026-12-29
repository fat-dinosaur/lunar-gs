"""Exact algebra for R256. No experimental data or imports from R252."""
import argparse
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path


def verify(rows, action, error, theta):
    """Check the original loss for every world and equality at the stated radius."""
    errors = []
    for world in rows:
        for d, a in zip(world, action, strict=True):
            assert (a - d) ** 2 <= d**2 + theta**2
            errors.append(abs(a - d))
    assert max(errors) == error


def independent(rows, theta):
    # For error <= 1 take the point nearest zero in each allowed error interval.
    action = []
    tight = False
    for values in zip(*rows, strict=True):
        lo, hi = min(values), max(values)
        assert hi - lo <= 2
        tight |= hi - lo == 2 or (lo <= 0 <= hi and max(abs(lo), abs(hi)) == 1 + theta)
        action.append(min(lo + 1, max(0, hi - 1)))
    assert tight
    verify(rows, action, 1, theta)


def square(theta):
    s = min(1 + theta, F(2))
    # Coordinates after orienting the second and third rows by minus signs.
    z = (-3*s/4, -3*s/4, -3*s/4, 9*s/4)
    simplex = [tuple(F(1) if j == i else F(-1, 3) for j in range(4))
               for i in range(4)]
    rows = [tuple(x*3*s/4 + y for x, y in zip(row, z, strict=True)) for row in simplex]
    corners = [(-s, s, s), (0, s, s), (-s, 0, s), (-s, s, 0)]
    assert sorted(rows) == sorted((a, -b, -c, -a+b+c) for a, b, c in corners)
    assert all(sum(row) == 0 for row in rows)
    independent(rows, theta)
    b = min(theta, F(3, 2))
    action = (-b, -b, -b, 3*b)
    # First three rows can be zero. The last can be 3s. Sum zero forces
    # 3s - R <= 3 min(R, theta).
    lower = max(3*s/4, 3*s - 3*theta)
    assert lower == (3 if theta <= 1 else max(6 - 3*theta, F(3, 2)))
    verify(rows, action, lower, theta)
    return str(lower)


def hyperplane(w):
    # One equation sum w_i x_i = 0 on R^4. Last active weight is one.
    total = sum(w)
    cap = 2*(total - max(w))
    rows = []
    for j, weight in enumerate(w):
        world = [(cap if i == len(w) - 1 else 0) -
                 (0 if i == j else F(cap, total - weight)) for i in range(len(w))]
        assert sum(x*y for x, y in zip(world, w, strict=True)) == 0
        rows.append(world + [0]*(4 - len(w)))
    assert all(max(col) == (cap if i == len(w)-1 else 0)
               for i, col in enumerate(zip(*rows, strict=True)))
    jung2 = F(cap, total)
    assert jung2 == F(4, 3)
    for theta in (F(6, 5), jung2):
        independent(rows, theta)
        a = [-theta]*(len(w)-1) + [theta*(total-1)] + [0]*(4-len(w))
        assert sum(x*y for x, y in zip(a[:len(w)], w, strict=True)) == 0
        verify(rows, a, cap - a[len(w)-1], theta)
    return str(cap - (total-1)*F(6, 5))


def det(a, b, c):
    return (b[0] - a[0])*(c[1] - a[1]) - (b[1] - a[1])*(c[0] - a[0])


def weights(nodes, p):
    a, b, c = nodes
    return tuple(F(v, det(a, b, c)) for v in
                 (det(p, b, c), det(a, p, c), det(a, b, p)))


def interp(points):
    bases = [triple for triple in combinations(points, 3) if det(*triple)]
    coeffs = [tuple(map(abs, weights(basis, p))) for basis in bases for p in points]
    return [str(max(map(max, coeffs))), str(max(map(sum, coeffs)))]


def strict(points, first3, expected):
    assert det(*points[:3])
    rows = [[sum(x*y for x, y in zip(v, weights(points[:3], p), strict=True))
             for p in points] for v in first3]
    assert all(0 in col for col in list(zip(*rows, strict=True))[:3])
    independent(rows, F(0))
    verify(rows, [0]*len(points), expected, F(0))


def run():
    corners = list(product((0, 1), repeat=2))
    grid = [(0, 1), (0, 0), (1, 2), (1, 0), (0, 2), (1, 1)]
    sparse = [(0, 0), (2, 0), (0, 2), (3, 3), (-2, -2)]
    strict(grid, [(0, 1, 1), (-1, 1, 1), (-1, F(1, 2), 0), (-1, 0, 1)], 5)
    strict(sparse, [(0, 1, 1), (F(-2, 3), 1, 1), (-1, 0, 1), (-1, 1, 0)], F(13, 3))
    projections = {k: interp(v) for k, v in
                   [('corners', corners), ('grid', grid), ('sparse', sparse)]}
    assert list(projections.values()) == [['1', '3'], ['2', '5'], ['3', '5']]
    slopes = [hyperplane(w) for w in ((1, 2, 2, 1), (1, 1, 1))]
    assert slopes == ['2', '8/5']
    return {'corners_by_theta': {str(F(j, 8)): square(F(j, 8)) for j in range(17)},
            'twice_J': '4/3', 'hyperplanes_at_6_over_5': slopes,
            'max_abs_coefficient_and_max_row_sum': projections,
            'strict_witness_radius': {'grid': '5', 'sparse': '13/3'}}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so that assertions are checked.')
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    output = Path(__file__).with_name('checks.json')
    summary = json.dumps(run(), indent=2, ensure_ascii=False) + '\n'
    if args.write:
        output.write_text(summary, encoding='utf-8', newline='\n')
    assert summary == output.read_text(encoding='utf-8')
    print(summary, end='')
