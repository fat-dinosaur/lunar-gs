"""Public arithmetic and safeguards only. No SPICE or local data dependencies."""
import json
import hashlib
import math
from pathlib import Path


def check(ok, key):
    if not ok:
        raise ValueError(key)


def load(name, digest):
    data = Path(__file__).with_name(name).read_bytes()
    check(hashlib.sha256(data).hexdigest()==digest, name)
    return json.loads(data)


def main():
    geo = load("geometry.json","a5e49e75ddb596d3309286a9ecc32a02125abbda02b9d96912ec0c5c92dda41f")
    tags = load("cadence.json","39b377b35fbe81707ad2cf030c91efa35e1869682bc6fe05b3b1ae68f05677da")
    rows = geo["centers_0m"]
    check([r["k"] for r in rows]==list(range(-7,8)) and geo["points"]==3*15*5, "support")
    for key,(lo,hi) in geo["range_all"].items():
        a,b = geo["range_0m"][key]
        check(lo<=a<=b<=hi and all(a<=r[key]<=b for r in rows),key)
    for r in rows:
        u,v = r["normal_u"],r["normal_v"]
        check(v>0 and abs(math.hypot(u,v)-1)<1e-12, "positive line normal")
        check(abs(u*r["dU_dh"]+v*r["dV_dh"])<1e-12, "fixed A1 tangent")
        for axis in ("north2","east2"):
            value = u*r[axis+"_u"]+v*r[axis+"_v"]
            check(abs(value-r[axis+"_perp"])<1e-12, "shift")
        check(abs(r["gap_m_per_normal_px"]*math.hypot(r["ground_E_px_m"],r["ground_N_px_m"])-1)<.002,
              "ray gap vs mapped normal")
    for j,meta in enumerate(geo["timing"],1):
        q = tags[meta["pid"]]
        check(abs(q["span_s"]-meta["span_seconds"])<1e-6,"time span")
        for frame in ("bus","nac"):
            t = q[frame]["relative_s"]
            intervals = [b-a for a,b in zip(t,t[1:])]
            check(min(intervals)>0 and t[0]<0 and t[-1]>=q["span_s"],"bracket")
            check(sum(0<=x<=q["span_s"] for x in t)==q[frame]["knots_inside"], "knots")
        print(meta["pid"],"rows per 72 Hz cycle",1e6/(72*meta["period_us"]),
              "half mean-rate scale (centres, Hz)",7/q["span_s"])
    r = rows[7]
    for b in (.25,1,4,8):
        print("pressure px, du,dv, map m, ray m, A2 local y microrad, equivalent absolute us",
              b, *(round(b*x,6) for x in (r["normal_u"],r["normal_v"],r["normal_map_m_per_px"],
                    r["gap_m_per_normal_px"],1/r["omega2y"],1000/abs(r["timing2_px_per_ms"]))))
    print("length illustration px", .4*3.584/r["normal_map_m_per_px"])
    print("PASS (public summaries)")


if __name__=="__main__":
    main()
