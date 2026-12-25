"""Recompute table arithmetic, never infer per-cell proposals from digests."""
from fixed import F, content, record
from csv import DictReader
from itertools import product
from statistics import median

def summary():
    risk, time, tags = [list(DictReader(content(k+".csv").splitlines())) for k in ("risk","timing","predictions")]
    seeds = ["126037","126067","126089"]
    names = "strong mid weak flat plus minus blur wrong".split()
    methods = "init gs half single raw linked shift".split()
    trip = {(s,c,m) for s,c,m in product(seeds,names,methods)}
    trip.update((s,"wrong","if_ignored") for s in seeds)
    assert len(risk) == len(trip) == 171 and all(int(r["n"])==1089 for r in risk)
    data = {(r["seed"],r["case"],r["method"]):r for r in risk}
    assert set(data) == trip
    for rows in (time,tags):
        assert len(rows) == 24 and {(r["seed"],r["case"]) for r in rows} == set(product(seeds,names))
    for seed in seeds:
        rows = {r["case"]:r for r in tags if r["seed"]==seed}
        assert all(rows["plus"][key] == rows["minus"][key] for key in rows["plus"] if key!="case")
        assert all(rows["blur"][key]==rows["wrong"][key] for key in ("proposal","clean_integrals"))
        for name in names[:-1]:
            for method in methods[3:]:
                r = data[seed,name,method]
                assert int(r["harm_n"])==int(r["misses"])==int(r["empty"])==0
                assert int(r["moved_n"]) == int(r["improved_n"]) == int(r["full_n"])+int(r["short_n"])
        assert all(int(data[seed,"wrong",method]["moved_n"]) == 0 for method in methods[3:])
    def pool(ms,cn):
        rows = [data[s,c,ms] for s,c in product(seeds,cn)]
        def mean(col):
            vals = [F(r[col]) for r in rows if r[col]]
            return sum(vals,F())/len(vals) if vals else None
        def count(col):
            return sum(int(r[col]) for r in rows if r[col])
        return dict(scenes=len(rows),cells=count("n"),pits=sum(bool(r["depth_abs_m"]) for r in rows),
                    mae=mean("mae_m"),mse=mean("mse_m2"),depth=mean("depth_abs_m"),
                    moved=count("moved_n"),harmed=count("harm_n"),multi=count("multi") if ms in methods[3:] else None)
    models = {m:pool(m,names[:-1]) for m in methods}
    rows = [r for r in time if r["case"]!="wrong"]
    times = {k:median(F(r[k]) for r in rows) for k in ("main_ms","gs_ms")}
    paired = [F(r["main_ms"])/F(r["gs_ms"]) for r in rows]
    assert len(paired)==21
    tested = pool("linked",["strong"])
    w = pool("init",["strong"])
    gains = [F(data[s,"strong","init"]["mae_m"])-F(data[s,"strong","linked"]["mae_m"]) for s in seeds]
    depths = [F(data[s,"strong","init"]["depth_abs_m"])-F(data[s,"strong","linked"]["depth_abs_m"]) for s in seeds]
    assert min(gains)>0 and min(depths)>0 and min(int(data[s,"strong","linked"]["improved_n"]) for s in seeds)>=2
    assert tested["moved"]*20 >= tested["cells"] and tested["mae"]*20 <= 19*w["mae"]
    assert times["main_ms"] <= times["gs_ms"]
    return dict(pooled=models,strong=tested,strong_drop=1-tested["mae"]/w["mae"],
                times=times,ratio_medians=times["main_ms"]/times["gs_ms"],
                paired_ratio_median=median(paired),faster=sum(t<1 for t in paired),
                ignored=pool("if_ignored",["wrong"]))


if __name__ == "__main__":
    record("tables",summary())
