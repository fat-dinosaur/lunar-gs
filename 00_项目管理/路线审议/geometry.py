"""Third strategy review. Only the public nominal A center and artificial examples."""
import csv
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def bounds():
    with (ROOT/"04_月球数据/repeat_geometry/nominal.csv").open(encoding="utf-8") as f:
        row,=[r for r in csv.DictReader(f) if r["site"]=="primary" and
              float(r["east"])==float(r["north"])==0]
    a,b,g=(float(row[k]) for k in ("A1_em","A2_em","A_convergence"))
    c1,c2,cg=map(math.radians,(a,b,g))
    cosaz=(math.cos(cg)-math.cos(c1)*math.cos(c2))/(math.sin(c1)*math.sin(c2))
    assert abs(a-b)<=g<=a+b and -1<=cosaz<=1
    print("A center degrees:",a,b,abs(a-b),g,math.degrees(math.acos(cosaz)))
    print("sun separation, phase difference:",float(row["A_solar_angle"]),
          abs(float(row["A1_phase"])-float(row["A2_phase"])))
    theta=math.radians(21.5)
    def logratio(x,gain):
        # Artificial overhead sun. Normal proportional to (x,0,1).
        c,s=math.cos(theta),math.sin(theta)
        return math.log(gain)+math.log1p(c+x*s)-math.log1p(c-x*s)
    expected=2*math.sin(theta)/(1+math.cos(theta))
    h=1.e-5
    central=(logratio(h,2)-logratio(-h,2))/(2*h)
    assert abs(central-expected)<1.e-9
    print("equal emission, gain 2, log offset and derivative:",logratio(0.,2),central)
    first,second=(.75,.25),(.25,.75)
    for rho in ((1,1),(1,3)):
        a,b=(math.fsum(p*r for p,r in zip(w,rho)) for w in (first,second))
        print("artificial reflectance:",rho,"measurements:",a,b,"ratio:",b/a)


if __name__=="__main__":
    bounds()
