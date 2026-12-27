"""Bridge R221's numerical renderer to the independent R230 enclosure."""
import csv
from pathlib import Path
import sys
import math
from fractions import Fraction as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from enclosure import ROOT, grids, np, NAMES, MATS, need
from certificate import PHASE, SCALE, CURVE, limits, weighted_ceil
sys.path.insert(0, str(ROOT/"R221"))
from engine import Trial, MATS as OLD_MATS, LAWS, NAMES as OLD_NAMES


def derivative_arithmetic():
    # Only involves rational upper bounds. The vector bounds are checked in constants().
    a, b, f = F(41, 100), F(16001, 100000), F(17454, 100000)*F(1001, 1000)
    u, w = F(188, 1000), F(25, 10000)
    p, q = F(31, 1000), F(62, 10000)
    need(a*b < F(7, 100) and f/(1-a*b) < u and a*b*u*u/(1-a*b) < w, "ray derivative")
    need(b*u < p and b*(u*u+w) < q, "slope derivative")
    need(1-F(3,2)*b > F(3,4), "intensity")
    need(2*p <= F(62,1000) and 2*q+4*p*p < F(17,1000), "LS terms")
    m = F(12,88)
    need(m*u < F(26,1000) and m*(u*u+w)+(m*u)**2 < F(6,1000), "material")
    need(2*F(62,1000)+F(26,1000) <= F(15,100), "log first")
    need(2*F(17,1000)+F(6,1000)+F(15,100)**2 < F(7,100), "log second")
    need(F(7,100) * F(1,10)**2 / 8 == F(CURVE, SCALE), "chord")
    need(F(4,5)**18/math.factorial(18) < F(3,10**18), "trig remainder")
    need(2*F(1,2)**41 / 41 / (1-F(1,4)) < F(3,10**14), "log remainder")
    # A chord passing through a constant vector can have zero centred error.
    need(limits([[1000000, -1000000], [-1000000, 1000000]])[0] == 0, "chord test")
    need(weighted_ceil(4000, 4000) == 4001, "pooled rounding")


def main():
    derivative_arithmetic()
    need(tuple(OLD_NAMES[:5]) == NAMES, "label order")
    shifts = np.column_stack((np.arange(-8, 9)/10., np.zeros(17)))[:, None, None, :]
    worst = radius = 0.
    count = 0
    for run, n in (("locked", 3), ("dense", 5)):
        for j in range(12):
            src = Trial(j, (1, 3), "big", n)
            for material, D in grids(j, n):
                need(material in MATS and D.v.shape == (17, 5, 85), "layout")
                for i in range(5):
                    l, p, q, right = src.anonymous(i, OLD_MATS.index(material), LAWS.index("LS"))
                    observed = l - np.log(p[:, 1]) - right(shifts) + np.log(q[:, 1])
                    diff = float(np.max(np.abs(observed-D.v[:, i, :])))
                    need(diff <= D.r and diff < 1.e-11, "different forward models")
                    worst, radius = max(worst, diff), max(radius, D.r)
                    count += observed.size
    need(count == 2*36*5*17*85, "node count")
    print("node entries", count, "max difference", worst, "largest radius", radius)

    def read(file):
        with (HERE/file).open(encoding="ascii", newline="") as fp:
            return list(csv.DictReader(fp))
    def key(t):
        return t["run"], t["j"], t["material"]
    cells = read("bounds.csv")
    by_case = {key(s): s for s in cells}
    seen = set()
    for r in read("fits.csv"):
        b = by_case[key(r)]
        p = r["phase"]+"_"+r["candidate"]
        lo, hi = int(b[p+"_lo"]), int(b[p+"_hi"])
        value = F(r["rms"])*SCALE
        need(lo <= value <= hi, "fitted minimum inconsistent with bound")
        seen.add((*key(r), p))
    need(len(seen) == len(by_case)*5*len(PHASE) == 1080, "fit count")
    for r in read("decisions.csv"):
        b = by_case[key(r)]
        need(all(r[p+"_winner"] == "true" and F(r[p+"_d"]) == F(4, 5)
                 for p in PHASE), "winning fits")
        need(r["choice"] == "reject" and "ratio" in r["reason"], "gate")
        need(F(r["max_ratio"])*10**6 >= int(b["ratio_lo_ppm"]), "ratio bound")
    print("all recorded fits enclosed, verdicts consistent")


if __name__ == "__main__":
    main()
