"""封存后从表格复查边缘、时钟残差分解和替换一次轨道的后果。只读 R015。"""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok):
    if not ok:
        raise ValueError("封存或对照不匹配")


def load(name):
    with (HERE/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def verify():
    seal = (HERE/"seal.json").read_bytes()
    require(hashlib.sha256(seal).hexdigest()=="5010872dc9bdcf43ea79f407ef399dd52913a77051e3d95b9049b0e567b7b1e2")
    for group in json.loads(seal).values():
        for p,h in group.items():
            require(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h)
    data=json.loads((HERE/"results.json").read_bytes())
    for key,item in data["clocks"].items():
        for start,stop,n in [("preroll","start",1024),("start","stop",52224)]:
            ticks=item[stop]["ticks"]-item[start]["ticks"]
            us=ticks*1e6/65536
            exact=n*item["xml_us"]
            pds=n*item["period_us"]
            dt=(item[stop]["clock_et"]-item[start]["clock_et"])*1e6
            # 用两个独立区间检验与向下量化是否兼容，不据此推断生成算法。
            require(int(exact*65536/1e6)==ticks)
            print(key,stop,"ticks",ticks,"XML × 65536",round(exact*65536/1e6,6),
                  "µs 分量及总和",*[round(v,5) for v in (dt-us,us-exact,exact-pds,dt-pds)])
    points=load("points.csv")
    selections={}
    for solution in ("grail","regular"):
        rows=[r for r in points if r["solution"]==solution]
        def key(r):
            return r["location"],int(r["height_m"])
        require(len(rows)==len(set(map(key,rows)))==130)
        valid={key(r) for r in rows if r["ok1"]==r["ok2"]=="1"}
        selections[solution]=valid
        for first,last in [(40,5039),(43,5038),(25,5020),(43,5020)]:
            for interp in ("center","bilinear"):
                a,b=(first-.5,last+.5) if interp=="center" else (first,last)
                use={key(r) for r in rows if all(r["s"+i] and a<=float(r["s"+i])<b
                                                and 0<=float(r["l"+i])<52223 for i in ("1","2"))}
                expected=({("E-2048_N2048",8000)} if solution=="grail" and first==25 else set())
                require(use==valid|expected)
                if expected:
                    print(solution,first,last,interp,"反序假设新纳入",sorted(expected))
        print(solution,"主列界、顺序物理区与保守交集双景共同点",len(valid))
        for region in ("center","overlap_probe","1024","2048"):
            x=[r for r in rows if region in r["location"]]
            print(region,sum(key(r) in valid for r in x),"/",len(x))
    require(selections["regular"]-selections["grail"]=={("center",1000)}
            and not selections["grail"]-selections["regular"])
    effects=load("effects.csv")
    require(len(effects)==len({(r["apply"],r["mode"]) for r in effects})==49)
    for r in effects:
        if r["mode"] in ("as_pa","regular","no_half","no_one"):
            print(r["mode"],r["apply"],"间隔、径向、三维 m",
                  *[round(float(r[k]),6) for k in ("gap_m","radial_m","error3d_m")])
    print("封存后复核通过")


if __name__=="__main__":
    verify()
