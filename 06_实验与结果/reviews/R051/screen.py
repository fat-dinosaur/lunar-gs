"""Additional pressure cases from R051, independent two-sample derivative lower bound."""
from fractions import Fraction as F

import numpy as np

from rational import V, box_step, check, normal


def nested(pm):
    tau = F(1, 10**5)
    eps = F(1, 10**10)
    y = []
    for j in range(17):
        lo, hi = box_step(j-F(15, 2), V+tau*tau)
        v = F(round((lo+hi)*2**47), 2**48)
        check(0 <= v <= 1 and max(abs(v-lo), abs(v-hi)) < eps, "step sample")
        y.append(v)
    # Compare any feasible f with the maximizer S(u)=1_{u>7.5} of the increment.
    delta = 2*box_step(F(1, 2), V)[1]-1-(y[8]-y[7]-2*eps)
    r = F(1, 32)
    minimum_w = normal(F(7, 2))[1][0]/2 * r/(V+r)
    k1 = normal(F(3, 2))[0][0]-normal(F(1, 2))[0][1]
    tail = 2*normal(F(5, 2))[1][1]
    lower = k1-F(9, 16)*(2*r+delta/minimum_w)-tail
    check(delta > 0 and lower > F(18, 100), "independent positive derivative")
    rows = {}
    k = pm._kernel
    for n, start in ((2, 7), (9, 4), (13, 2), (17, 0)):
        b = [int(i+start == 7) for i in range(n)]
        z = y[start:start+n]
        bound = pm.slope(z, eps, b)
        row = np.array([b], dtype=np.int64)*k.P
        fit = k._fit(n, 1)[0]
        norm = np.abs(np.rint(fit[:, 7-start, :]*k.P)).sum(axis=1)
        weights = k.witness(row, 1)[2][:, 0]
        check(np.array_equal(weights == 0, norm > 4*k.P), "unexpected row suppression")
        rows[str(n)] = dict(slope=list(map(float, bound)), max_unchecked_norm=float(norm.max()/k.P),
                            suppressed=np.flatnonzero(weights == 0).tolist())
    check(rows["9"]["slope"][0] > 0 > rows["17"]["slope"][0], "nested regression")
    check(rows["2"]["slope"][0] < 0, "two-pixel regression")
    return dict(tau=str(tau), eps=str(eps), y7=str(y[7]), y8=str(y[8]),
                increment_slack=float(delta), minimum_weight=float(minimum_w),
                independent_derivative_floor_1e12=(lower*10**12)//1, windows=rows)
