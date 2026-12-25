"""Exact one-detector response for fixed subcell masses and piecewise linear effective kernels."""
from fractions import Fraction as Q
from itertools import combinations

from optical import PSF, num


def support(blocks, edges, masses, coefficients):
    """Return lower and upper for a signed contrast. No cross-view sufficiency claimed."""
    edges, masses, coefficients = [list(map(num, v)) for v in (edges, masses, coefficients)]
    if (not blocks or len(coefficients) != len(blocks) or len(edges) != len(masses)+1
            or any(not k.psf.n for k in blocks)
            or any(t not in edges for k in blocks for t in k.knots)):
        raise ValueError("need complete knots of piecewise linear kernels")
    base = joint = conditional = independent = Q(0)
    for a, b, volume in zip(edges, edges[1:], masses):
        size = b-a
        if size <= 0 or not 0 <= volume <= size:
            raise ValueError("inconsistent mass or subcell")
        slope = Q(0)
        for block, v in zip(blocks, coefficients, strict=True):
            left, right = block.at(a), block.at(b)
            base += v*volume*(left+right)/2
            t = v*(right-left)/size
            slope += t
            conditional += abs(t)*volume*(size-volume)/2
            independent += abs(t)*size**2/8
        joint += abs(slope)*volume*(size-volume)/2
    return dict(center=base, shared_halfwidth=joint, fixed_mass_independent=conditional,
                mass_free_independent=independent, interval=[base-joint, base+joint])


def example():
    # Two unit pixels blurred by a common unit box. A two-cell symmetric
    # mass-preserving approximation of a triangle is exactly that box.
    p = PSF("1/2", 2)
    blocks = [p.block(i, i+1) for i in (0, 1)]
    # Redundant knots from the equal densities may be merged.
    for block in blocks:
        full = [(x, block.at(x)) for x in block.knots]
        keep = [0, len(full)-1]
        for i in range(1, len(full)-1):
            (a, u), (b, v), (c, w) = full[i-1:i+2]
            if (v-u)*(c-b) != (w-v)*(b-a):
                keep.append(i)
        block.knots = [full[i][0] for i in sorted(keep)]
        block.values = [full[i][1] for i in sorted(keep)]
    edges = sorted({x for block in blocks for x in block.knots})
    result = support(blocks, edges, [0, "1/4", 0], [1, 1])
    assert result["shared_halfwidth"] == 0 and result["fixed_mass_independent"] == Q(3, 16)
    # The two exterior ramps contribute another 1/4 if even their zero masses are unknown.
    assert result["mass_free_independent"] == Q(1, 2)
    # Exhaust 28 binary placements with mass 2/8 in the shared cell.
    trials = 0
    for coefs in ((1, 1), (1, -1), (2, -3), (1, 0)):
        predicted = support(blocks, edges, [0, "1/4", 0], coefs)
        measured = []
        for cells in combinations(range(8), 2):
            val = sum(c*b.at(Q(1, 2)+Q(2*i+1, 16))/8
                      for i in cells for c, b in zip(coefs, blocks))
            measured.append(val)
            trials += 1
        assert [min(measured), max(measured)] == predicted["interval"]
    return dict(center=str(result["center"]), placements=trials,
                halfwidth_independent=str(result["mass_free_independent"]),
                halfwidth_fixed_mass_independent=str(result["fixed_mass_independent"]),
                halfwidth_joint=str(result["shared_halfwidth"]))
