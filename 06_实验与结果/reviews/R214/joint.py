"""Fixed translations only. Test a four-reading separator and the corresponding contact.

All radiances and weights are integrated in ray coordinates. For assumptions needed
by the one-dimensional reduction, see JOINT.md. Passing a sampled sign check is
not a proof of the continuous sign. No general-purpose optimizer is used.
"""

from pathlib import Path
import math
import numpy as np
import quadrature as q

R = 16.0
D = 0.5
T = 0.04
AREA = q.eta(R, D)


class Window:
    def __init__(self, item):
        H, L, (ha, h, la, l, w) = item
        # The strong channel cannot be smaller than its LS baseline on overlap.
        assert np.min(ha - h) > 0 and np.min(ha * l - h * la) > 0
        self.h = H + w @ h
        self.l_shared = w @ l
        self.l_only = L
        self.w = w
        self.rho = h / l
        self.hw = h * w
        self.lw = l * w
        self.rmin = self.rho.min()
        self.max_second = np.max((la - l) / (ha - h))
        # Fractional allocation of extra LS mass in increasing order of h/l.
        idx = self.rho.argsort()
        self.hs = np.cumsum(self.hw[idx])
        self.ls = np.cumsum(self.lw[idx])
        self.ratios = self.rho[idx]

    def low(self, C):
        return self.l_shared + C * self.l_only

    def frontier(self, C, x):
        # At our cut the secondary law and high-only extra mass have worse slopes.
        demand = (x - self.h) / (C - 1)
        k = int(np.searchsorted(self.hs, demand))
        assert 0 < k < len(self.hs)
        r = self.ratios[k]
        assert 1 / r > max(0, self.max_second)
        boost = self.ls[k - 1] + (demand - self.hs[k - 1]) / r
        return self.low(C) + (C - 1) * boost, r


def flat(law, C):
    return 1 + AREA * ((C if law == "II" else C * (q.c + q.v[2])) - 1)


def contact(W, E, law, C):
    A = flat(law, C)
    hw, lw = W.h, W.low(C)
    he, le = E.h, E.low(C)
    # Compare both worlds for the same shift. In the hill W is strong
    # at lamp 2, E at lamp 1. Flat uses the same channel names.
    m1 = W.rmin - hw / lw
    m2 = E.rmin - he / le
    assert min(m1, m2) > 0
    u = lw * A * math.exp(T)
    assert 1 < u / he < 1 + (A - 1) and u / he < C
    best, r = E.frontier(C, u)
    safety = (he / le) / r - u / (u + (A - 1) * he)
    assert safety > 0
    # Supporting line r*L <= H + intercept. See the two endpoint test.
    intercept = best * r - u
    assert 0 <= intercept <= (A - 1) * he
    return dict(
        M=math.log(hw * he / (lw * le)) - 2 * math.log(A) - 2 * T,
        Phi=math.log(hw / (A * best)) - T,
        delta_U=u / he - 1,
        cutoff=r,
        m1=m1,
        m2=m2,
        intercept=intercept,
        intercept_slack=(A - 1) * he - intercept,
        slope_slack=safety,
        slope_vs_second=1 / r - max(0, E.max_second),
    )


def example(W, E, order):
    C = 2.272
    A = flat("II", C)
    # A feasible witness, independent of optimality. One region on the E overlap.
    mask = E.rho <= 1.0828
    u = W.low(C) * A * math.exp(0.03999)
    raise_by = (u - E.h) / E.hw[mask].sum()
    assert 0 < raise_by < C - 1
    he = E.h + raise_by * E.hw[mask].sum()
    le = E.low(C) + raise_by * E.lw[mask].sum()
    dy1 = math.log(W.low(C) / he) + math.log(A)
    dy2 = math.log(W.h / le) - math.log(A)
    assert max(abs(dy1), abs(dy2)) < T
    return dict(
        order=order,
        C=C,
        A=A,
        H_W=W.h,
        L_W=W.low(C),
        H_E0=E.h,
        L_E0=E.low(C),
        H_E=he,
        L_E=le,
        fraction=E.w[mask].sum(),
        material=1 + raise_by,
        delta_y=[dy1, dy2],
    )


def solve(order, direction, law):
    data = q.area_model(R, D, direction, law, order)
    W, E = map(Window, data)

    def val(C):
        return contact(W, E, law, C)

    # Local brackets. The projection M is checked against separate q.ratio.
    a, b = (2.26, 2.28) if law == "II" else (1.70, 1.73)
    left, right = val(a), val(b)
    for c in [a, b]:
        assert abs(val(c)["M"] - q.score(data, R, D, law, c)) < 2e-12
    cd = q.zero(lambda c: val(c)["M"], a, b)
    cj = q.zero(lambda c: val(c)["Phi"], a, b)
    assert cj > cd
    row = dict(
        n=order,
        translation=direction,
        contrast=law,
        C_D=cd,
        C_Y=cj,
        gain=cj - cd,
        at_D=val(cd),
        at_Y=val(cj),
    )
    if direction == "E" and law == "II":
        row["witness"] = example(W, E, order)
        mid = val(2.270)
        assert mid["M"] < 0 < mid["Phi"]
        row["at_227"] = mid
    print(order, direction, law, "D %.8f  Y %.8f  Phi(D) %.8f" % (cd, cj, val(cd)["Phi"]))
    return row


if __name__ == "__main__":
    assert __debug__
    data = [
        solve(n, direct, law)
        for n in (64, 128, 256)
        for direct in "ENWS"
        for law in ("II", "I")
    ]
    for a, b in zip(data[8:16], data[16:], strict=True):
        assert (a["translation"], a["contrast"]) == (b["translation"], b["contrast"])
        assert abs(a["C_Y"] - b["C_Y"]) < 2e-6
    q.record(Path(__file__).with_name("joint.json"), data, 2e-7)
