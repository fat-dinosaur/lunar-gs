"""Post-grid diagnostic for the two adjacent equal-weight certificates (not physical scenes)."""
from fractions import Fraction as Q
from itertools import product

from area import exact, model, q, verify


def balance(spec, proof):
    verify(spec, proof)
    _, (Lx, Ly), target, sources, _ = model(spec)
    assert len(sources) == 3 and list(map(q, proof["weights"])) == [Q(1, 3)]*3
    assert len(set(proof["caps"])) == 1
    tx, ty = target.s
    D = [(v.s[0]-tx, v.s[1]-ty) for v in sources]
    assert D == [(1, 0), (Q(-1, 2), 1), (Q(-1, 2), -1)]
    vertices = tuple(product((-Lx, Lx), (-Ly, Ly)))

    def ratio(i, p):
        x, y = p
        sx, sy = sources[i].s
        return (1-sx*x-sy*y)/(1-tx*x-ty*y)

    records, fixed, rest, capacity = [], [Q(0)]*3, q(proof["mass"]), Q(0)
    for cell in proof["cells"]:
        active, area = cell["active"], q(cell["area"])
        if active == [0, 1, 2]:
            capacity = area
            continue
        p = min(vertices, key=lambda p: sum(ratio(i, p) for i in active))
        cost = sum((ratio(i, p) for i in active), Q(0))/3
        assert cost == q(cell["min_covered"]) < 1
        for i in active:
            fixed[i] += area*ratio(i, p)
        records.append(dict(active=active, mass=area, p=p))
        rest -= area

    assert 0 < rest <= capacity
    avg = sum(fixed)/3
    wx, wy = (fixed[0]-avg)/rest, (fixed[1]-fixed[2])/(2*rest)
    den = 1+tx*wx+ty*wy
    assert den > 0
    slope = wx/den, wy/den
    assert abs(slope[0]) <= Lx and abs(slope[1]) <= Ly
    records.append(dict(active=[0, 1, 2], mass=rest, p=slope))
    assert sum(c["mass"] for c in records) == q(proof["mass"])
    total = [sum((c["mass"]*ratio(i, c["p"])
                  for c in records if i in c["active"]), Q(0)) for i in range(3)]
    assert len(set(total)) == 1
    gap = total[0]-q(proof["caps"][0])
    assert gap == q(proof["slack"])
    return exact(dict(cells=records, common_flux=total[0], minimax_gap=gap,
                      relaxed_feasible=gap <= 0))
