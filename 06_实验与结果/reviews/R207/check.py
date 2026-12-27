"""R207, read-only reproduction. All checks are deterministic and use the standard library."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import json

from directed import I, S, require, unit, SUN, VIEW
import area
import cones
import pack
import rings

HERE = Path(__file__).resolve().parent


def check_directions():
    path = HERE.parents[2]/"04_月球数据"/"ratio_geometry"/"vectors.json"
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=str)
    row, = [r["views"] for r in data if r["k"] == 0]
    for key, nominal in (("s", SUN), ("v", VIEW)):
        for x, v in zip(row, nominal, strict=True):
            require([y.ends() for y in unit(*x[key])] == [z.ends() for z in v], "k=0 mismatch")


def check_math():
    require(Q(1, factorial(23)) < Q(1, S), "Taylor")
    require(Q(2, 51)*Q(1, 3)**51*Q(9, 8) < Q(1, S), "atanh")
    with localcontext() as ctx:
        ctx.prec = 80
        for t in range(201):
            x = Decimal(t)/200
            u, v = I(str(x)), I(str(x+Decimal(".5")))
            for box, exact in ((u.decay(), (-x).exp()), (v.log(), (x+Decimal(".5")).ln()),
                               (u.sqrt(), x.sqrt())):
                require(box.lo <= S*exact <= box.hi, "decimal spot check")
    # Explicit scalar bounds in AREA.md, with e^x <= 1/(1-x) for 0 <= x < 1.
    r, a, b = Q(".038"), Q(".41"), Q(".013")
    require(max((1+a*r)/(1-b*r), (1+b*r)/(1-a*r)) < Q("1.017"), "half step")
    require(Q("1.017")**270 < 100 and 100/(1-a*r) < 110, "inverse")
    require(a/(512*(1-a*r)) < Q(".00082") and 540*110*Q(".00082") < 50, "jacobian")
    require(r/(1-Q(".014")*r) < Q(".04") and Q("100.04")+2/Q(".45") < 105, "log ratio")
    delta = Q("2e-10")
    cost = 105*delta/(1-105*delta)+2*Q("6.1")/Q(".2")*208000*delta
    require(cost < Q(".00254") and cost/(1-cost) < Q(".003"), "view perturbation")


def check_contrasts(data, exact_cycle):
    k = "rings" if exact_cycle else "zones"
    w = "max_axial_support_width_m" if exact_cycle else "max_axial_width_m"
    rows = data[k]
    require(len(rows) == 6 and data["old_plus_new_readings"] == 1088, "readings")
    require([sum(z["old_counts"][j] for z in rows) for j in (0, 1)] == [272, 272], "old")
    for z in rows:
        require(Q(z[w])**2+Q(".002")**2 < Q(".46")**2, "footprint")
    rounded = (".048156", "-.048135", ".000016") if exact_cycle else (".048359", "-.048155", ".000414")
    for t, pair, w, e in zip(rounded, data["decisions"], rows[::2], rows[1::2], strict=True):
        require(w["templates"] == e["templates"] == pair["templates"], "labels")
        require(w["side"] == 1 and e["side"] == -1 and w["length"] == e["length"], "sign")
        imbalance = Q(abs(w["old_counts"][0]-e["old_counts"][0]), w["length"])
        allowance = Q(".04")+imbalance if exact_cycle else Q(".046")
        for val in (Q(t), Q(pair["threshold"])):
            require(Q(pair["low_upper"])+allowance < val < Q(pair["high_lower"])-allowance,
                    "reported threshold")


if __name__ == "__main__":
    check_directions()
    check_math()
    print("OK: k=0 directions, remainders, 603 spot checks, perturbation constants")
    for source in (cones, rings, area, pack):
        data = source.certificate()
        archived = (HERE/(source.__name__+".json")).read_text(encoding="ascii")
        require(archived == json.dumps(data, indent=2, sort_keys=True)+"\n", "archive")
        if source in (rings, area):
            check_contrasts(data, source is rings)
        print("OK:", source.__name__)
