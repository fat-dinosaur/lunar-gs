"""R281. Run without flags to reproduce and compare every aggregate. No fitting."""
from pathlib import Path
import argparse
import csv
import io
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import ROOT, HERE, Reader, groups, map_zones, need
from counts import Audit, hits
from linked import shared, contributions, sensitivity


def render(rows):
    buf = io.StringIO()
    write = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    write.writeheader()
    for row in rows:
        need(row.keys() == rows[0].keys(), "schema")
        write.writerow({k: format(v, ".15g") if isinstance(v,float) else v
                        for k,v in row.items()})
    return buf.getvalue()


def run():
    siblings = ROOT.parent
    reader = Reader(siblings/"dec29-polar/local/polar",
                    siblings/"dec29-real-init/local/polar_init/run/predictions",
                    siblings/"dec29-lab/local")
    audit = Audit()
    paired, lights, sites = [], [], []
    opposed = {}
    for site in "ABC":
        zones = map_zones(site)
        ref = reader.reference(site)
        keys = [site+"_"+light for light in ("30","270")]
        pairs = [reader.pair(k,ref,zones) for k in keys]
        data = [x for x,fb in pairs]
        h = [hits(*p) for p in pairs]
        g = [groups(d) for d in data]
        for i,k in enumerate(keys):
            audit.add(k,data[i],g[i],h[i])
            opposed[k] = int(data[i]["opposed"].sum())
        chart, changes = shared(site,data,g,h)
        paired.extend(chart)
        lights.extend(changes)
        sites.append(contributions(site,data,g,h))
        del data,h,g,pairs,zones,ref
    methods, supply = audit.finish()
    bands = reader.strips
    totals = {k: sum(x[k] for x in bands) for k in ("q","n","fine","gross")}
    need(len(bands)==36 and totals==dict(q=1768892,n=1420202,fine=897069,gross=60121),
         "original denominator")
    need(reader.archive_count==237 and audit.counts=={49:56,51:28,54:168,56:470}, "archive audit")
    bounds = sensitivity(sites)
    status = dict(archives=reader.archive_count, checks=dict(audit.counts),
                  largest_mae_gap_m=audit.max_abs_diff_m, bands=len(bands),
                  zero_bands=sum(x["n"]==0 for x in bands), totals=totals, opposed=opposed)
    tables = dict(methods=methods, supply=supply, blocks=audit.blobs, bands=bands,
                  paired=paired, lights=lights, bounds=bounds)
    result = {k+".csv": render(v) for k,v in tables.items()}
    result["audit.json"] = json.dumps(status,sort_keys=True,indent=2,allow_nan=False)+"\n"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true", help="create missing tables in an empty target only")
    args = p.parse_args()
    start = time.perf_counter()
    tables = run()
    if args.create:
        need(not any((HERE/k).exists() for k in tables), "never overwrite results")
    for name,body in tables.items():
        path = HERE/name
        if args.create:
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(body)
        else:
            need(path.read_text("utf-8")==body, name)
    print("created" if args.create else "verified", len(tables), "outputs",
          f"{time.perf_counter()-start:.2f} s")
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return
        print("peak working set",round(psutil.Process().memory_info().peak_wset/2**20,1),"MiB")


if __name__=="__main__":
    main()
