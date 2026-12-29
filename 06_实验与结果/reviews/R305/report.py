"""R305. Verify the complete seal before scoring. No prediction feedback."""
from pathlib import Path
import argparse
import csv
import io
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import HERE, KEYS, RANGES, load, need, np
from data import locked, station
from migration import analyze, rates, validate_summary
from sad import diagnostics

GROUPS = dict(transition=("area","domain","arm"),edge=("area","domain","arm"),
              pathways=("area","domain"),agreement=("area","low","origin"),
              sad=("area","origin"))


def totals(table,keys):
    data = {}
    for row in table:
        idx = tuple(row[k] for k in keys)
        if idx not in data:
            data[idx] = dict(pair="ALL",**{k:row[k] if k in keys else 0 for k in row if k!="pair"})
        for k,v in row.items():
            if k not in keys and k!="pair":
                data[idx][k] += v
    need(len(data)*6==len(table),"six pairs")
    table.extend(data.values())


def check(all_data):
    t = {(x["pair"],x["area"],x["domain"],x["arm"]):x for x in all_data["transition"]}
    base = t["ALL","full","fixed","base"]
    need((base["n"],base["gross"],base["fine"],base["q"])==(1420202,60121,897069,1768892),
         "fixed denominator")
    for key,z in t.items():
        p,area,dom,arm = key
        before = t[p,area,dom,"base"]
        need(all(z[k]==before[k] for k in ("q","n","gross","fine","nine")),"domain changed")
        validate_summary(z)
        if dom=="nine":
            need(z["n"]==t[p,area,"fixed",arm]["nine"],"nine split")
        rates(z)
    for row in all_data["pathways"]:
        key = row["pair"],row["area"],row["domain"]
        need(row["n"]==t[*key,"base"]["low_gross"],"edge cohort")
    for row in all_data["edge"]:
        key = row["pair"],row["area"],row["domain"]
        need(row["n"]==t[*key,"base"]["low_gross"],"same edge cohort")
        new = t[*key,row["arm"]]
        need(row["follow_gross"]+new["edge_from_nonedge"]==new["low_gross"],"new edge")
    for row in all_data["sad"]:
        if row["origin"]=="total":
            need(row["n"]==t[row["pair"],row["area"],"fixed","base"]["low_gross"],"SAD domain")


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    for row in rows:
        need(row.keys()==rows[0].keys(),"schema")
        writer.writerow({k:format(v,".15g") if isinstance(v,float) else v for k,v in row.items()})
    return buf.getvalue()


def collect():
    seal,info,rows = locked()
    tables = {name:[] for name in GROUPS}
    largest = 0.
    for site in "ABC":
        for key,regions,states,y,x,dt,zt,fb,gap in station(site,seal,info,rows):
            largest = max(largest,gap)
            current = analyze(regions,states,dt,zt,fb)
            current["sad"] = diagnostics(key,info,regions,states,y,x)
            for tab,values in current.items():
                tables[tab].extend(dict(pair=key,**z) for z in values)
            print(key,"E059 matched")
            del regions,states,y,x,dt,zt
    for name,table in tables.items():
        totals(table,GROUPS[name])
    check(tables)
    print("maximum baseline table difference",largest)
    return {k+".csv":render(v) for k,v in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    out = collect()
    if args.create:
        need(not any((HERE/f).exists() for f in out),"no overwrite")
    for k,body in out.items():
        path = HERE/k
        if args.create:
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(body)
        else:
            need(body==path.read_text(encoding="utf-8"),k)
    print("created" if args.create else "verified",len(out),"tables",round(time.perf_counter()-start,2),"s")
    try:
        import psutil
        print("peak MiB",round(psutil.Process().memory_info().peak_wset/2**20,1))
    except (ImportError,AttributeError):
        pass


if __name__=="__main__":
    main()
