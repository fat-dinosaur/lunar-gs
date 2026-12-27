"""Fixed-point checks linking the grid to outward enclosures."""
import json
from pathlib import Path
from bounds import I, S, need, at, gain, r
from trade import run


def diameter_at(x, y, before=False):
    f, p = (r.at if before else at)(I(x), I(y))
    p[2] += r.gain if before else gain
    m = [v-t for t, v in zip(f, p)]
    need(max(t.b for t in f) < I("1.027").a, "curbing inactive")
    return I.raw(max(v.a for v in m)-min(v.b for v in m),
                 max(v.b for v in m)-min(v.a for v in m))


def main():
    path = Path(__file__).resolve().parent
    d = json.loads((path/"grid.json").read_text("ascii"))
    cert = json.loads((path/"bounds.json").read_text("ascii"))
    revised = diameter_at(20, "-18.75")
    previous = diameter_at("33.25", "-2.75", True)
    observed = I(str(d["certified_choice"]["diameter"]))
    need(observed.a-100000 <= revised.a <= revised.b <= observed.b+100000, "grid")
    need(revised.a > I(".039728").b and revised.b < cert["certificate"]["upper_units"]
         < I(".03976").b < I(".03978").a < previous.a, "ranking")
    need(len(d["conditions"]) == 3, "groups")
    for row in d["conditions"]:
        need(row["n"] == 1305 and row["restricted_n"] == 319, "search count")
    need(run()["min_lower_units"] > I(".0398").b, "trade")
    need((I(2).log()*2 + I("1.15").log()).a > I("1.515").b, "ratio")
    print("R219", previous.fmt(), "R224", revised.fmt(), "PASS")


if __name__ == "__main__":
    main()
