"""Check the small counterexamples in C_路线裁决.md using disclosed tables."""
from pathlib import Path
import csv
from math import cos, isclose, pi
from statistics import median

ROOT = Path(__file__).resolve().parents[1].parent
EXP = ROOT / "06_实验与结果"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def read(path):
    with path.open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def sq(values):
    return sum(x*x for x in values)


def score(y, d):
    return 2*sum(a*b for a, b in zip(y, d, strict=True))-sq(d)


def examples():
    # Three affine-detrended pixels. A shared error equals the proposed update.
    delta = (1, -2, 1)
    reverse = tuple(-x for x in delta)
    shifted = (-2, 1, 1)
    check(sum(delta) == 0 and sum(i*x for i,x in enumerate(delta)) == 0, "P")
    # Projecting the shifted control also removes its linear part.
    shifted_resid = tuple(-x/2 for x in delta)
    check(all(shifted[i]-shifted_resid[i] == 1.5*(i-1) for i in range(3)), "shift")
    check([score(delta, d) for d in (delta, reverse, shifted_resid)] ==
          [6, -18, -7.5], "false-positive controls")

    # H selects only the first component. No masking reveals the second one.
    target, proposed = (1, 0), (1, 2)
    check(score(target[:1], proposed[:1]) == 1 and score(target, proposed) == -3,
          "null mode")
    # A 2D covariance difference with both signs.
    c0, c1 = (1, 4), (4, 1)
    u, v = (3, 0), (0, 3)
    check(all(x+s == y+t == 4 for x,y,s,t in zip(c0,c1,u,v,strict=True)), "mix")
    # Free shared albedo. Reduced single-amplitude information for unit noise
    # and equal, non-zero albedo responses is half the squared contrast.
    def reduced(a,b):
        return a*a+b*b-(a+b)**2/2
    check(reduced(2,2) == 0 and reduced(2,3) == .5, "reflection")


def main():
    examples()
    ratio = [2.25*330/201670*(16+12*cos(2*pi*k/65)+2*cos(4*pi*k/65))**2
             for k in range(65)]
    check(min(ratio)<1<max(ratio), "not Loewner ordered")
    print("Variance ratio by column mode", min(ratio), max(ratio))
    rows = read(EXP/"replication/E027/tables/scenes_01.csv")
    check(len(rows)==3072,"row count")
    for family, expected in [("crater",94.0304),("rim",67.0665),("rough",263.6255)]:
        signal = []
        for regime in ("nominal","middle","stress"):
            sub = [r for r in rows if (r["family"],r["method"],r["regime"]) ==
                   (family,"plane",regime)]
            a = {int(r["group"]):float(r["a"]) for r in sub}
            check(len(sub)==64 and set(a)==set(range(64)), "panel")
            signal.append(a)
        check(signal[0]==signal[1]==signal[2], "truth shared")
        val = 1000*median(signal[0].values())
        check(isclose(val,expected,abs_tol=.00005), "amplitude")
        print("Median A (mm)",family,round(val,4))
    for regime, count in [("nominal",25),("middle",12),("stress",30)]:
        actions = [r for r in rows if r["method"]=="strict" and r["regime"]==regime
                   and int(r["action"])]
        check(len(actions)==count and {r["family"] for r in actions}=={"rough"},"actions")
    site = read(ROOT/"04_月球数据/repeat_geometry/nominal.csv")
    check(len(site)==210, "sites")
    for which in ("primary", "reserve"):
        vals = [r for r in site if r["site"] == which]
        check(len(vals)==105 and all(not r["failures"] for r in vals), "admission")
        print(which, {k:[min(float(r[k]) for r in vals),max(float(r[k]) for r in vals)]
              for k in ("axis_deg","sun_cross_min","sun_cross_max")})
    print("OK")


if __name__ == "__main__":
    main()
