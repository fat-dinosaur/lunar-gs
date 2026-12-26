"""R052. Exact sample-perturbation thresholds for the exported binary64 data."""
from fractions import Fraction as F
from itertools import product
import json

from audit import H, HERE, analyze, require


def thresholds(layers, m):
    direction, tolerance = [], []
    for h,s,c,sign in product(H,range(3),range(3),(-1,1)):
        rows = [r for r in layers[m,1,0,h] if (r.surface,r.camera) == (s,c)]
        t = F(.02*h*sign)
        energy = sum(F(r.b)**2 for r in rows)
        norm1 = sum(abs(F(r.b)) for r in rows)
        num = sum(F(r.b)*(F(r.high if sign==1 else r.low)-F(r.a)) for r in rows)
        direction.append((num*sign/norm1, (h,s,c,sign)))
        tolerance.append(((abs(t)*energy/4-abs(num-t*energy))/norm1, (h,s,c,sign)))
    out = {}
    for name, rows in (("direction",direction), ("relative25",tolerance)):
        radius, key = min(rows)
        require(radius > 0)
        out[name] = dict(key=key, radius=float(radius), exact=str(radius))
    return out


def compare(layers,steps):
    def power(r):
        return abs(r.j-r.b)
    out = []
    for h in H:
        pos, signed = (layers[m,1,0,h] for m in ("positive5","signed5"))
        require(all((p.surface,p.camera,p.phase,p.support)==(s.surface,s.camera,s.phase,s.support)
                    for p,s in zip(pos,signed,strict=True)))
        counts = dict(bias=0,tangent=0,nonlinear=0)
        for s,c,sign in product(range(3),range(3),(-1,1)):
            r = steps["positive5","full",h,s,c,sign]
            counts[max(counts,key=lambda k:abs(getattr(r,k)))] += 1
        out.append(dict(h=h, largest=counts, negative_rows=sum(r.negative>0 for r in signed),
                        max_negative=max(r.negative for r in signed),
                        positive_better=sum(power(p)<power(s) for p,s in zip(pos,signed))))
    return out


def run():
    result, _, steps, layers = analyze()
    out = {"paired": compare(layers,steps)}
    for m in ("positive5","inv_high10"):
        out[m] = thresholds(layers,m)
    path = HERE / "bounds.json"
    text = json.dumps(out,sort_keys=True,indent=2)+"\n"
    if path.exists():
        require(path.read_text(encoding="ascii")==text)
    else:
        path.write_text(text,encoding="ascii",newline="\n")
    ref = json.loads((HERE/"reference.json").read_bytes())
    selected, small = ref["selected"], ref["small_step"]
    require(max(max(v["order_difference"]) for v in selected.values())<1e-24)
    require(max(max(map(abs,v["stored_minus_new"])) for v in selected.values())<2e-16)
    require(tuple(r["t"] for r in small) == ("0","0.00001","0.01"))
    require(float(small[0]["step"]) < -.00059 and float(small[1]["step"]) < -.00058)
    require(abs(float(small[2]["step"])-result["methods"]["positive5"]["worst"]["full"]["step"])<2e-14)
    # The geometric enclosure below is detailed in README.md.
    require(.0037 < result["methods"]["positive5"]["worst"]["full"]["energy"])
    require((8/.0037)**.5 * .45 < 21)
    print(text)


if __name__ == "__main__":
    run()
