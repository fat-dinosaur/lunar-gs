"""Preserve E014 station_windows schema. An exact fallback never erases an interpolation miss."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math

import numpy as np
from threadpoolctl import threadpool_info

from contract import HERE, PLAN, PIDS, R, check, locked, reuse, table
from runtime import build, esu, jacobian, pair, project, world
from reiner_orbit.support import windows

CFG = PLAN["sites"]
LEVELS = list(range(-11000,11001,250))
api = reuse("sites","endpoints clearance check_site summary",
            Counter=Counter, math=math, lru_cache=lru_cache, np=np, CFG=CFG, LEVELS=LEVELS,
            GUARDS=CFG["windows_px"], windows=windows, esu=esu, project=project, world=world,
            build=build, jacobian=jacobian)


def corners(cams,row):
    """Exact diagnostic for every unknown box on the same 89 nodes."""
    out = dict(site=row["site"], reason=row["interpolated"])
    positions = api.endpoints(world(float(row["lon_e_deg"]),float(row["lat_n_deg"])))
    masks = {m:[] for m in CFG["windows_px"]}
    for h in LEVELS:
        margins = []
        for p in positions:
            q = p*(1+h/R)
            for c in cams.values():
                try:
                    u,v = c.project(q)
                except ValueError:
                    margins.append(-math.inf)
                    continue
                ok = c.inside(u,v) and q @ (c.pose(v)[0]-q)>0
                margins.append(min(u-c.span[0]+.5,c.span[1]-.5-u,v+.5,c.nl-.5-v) if ok else -math.inf)
        for m in masks:
            masks[m].append("1" if min(margins)>m or (m==0 and min(margins)==0) else "0")
    for m,values in masks.items():
        out[f"exact_box_mask_{m}"] = "".join(values)
    return out


def publish(name,body,create):
    if create:
        with (HERE/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(body)
    else:
        check((HERE/name).read_text("utf8")==body, "changed "+name)


def run(create=False):
    check(all(r["num_threads"]==1 for r in threadpool_info()), "single thread")
    stations,_ = locked()
    rows, extra = [], []
    with pair() as cams:
        for j,v in enumerate(stations,1):
            row = api.check_site(cams,v)
            rows.append(row)
            if row["interpolated"]!="checked":
                extra.append(corners(cams,row))
            if j%40==0:
                print(j, "fallback",len(extra),flush=True)
    stats = api.summary(rows)
    print(stats["all"])
    publish("station_windows.csv",table(rows),create)
    publish("station_summary.json",json.dumps(stats,indent=2,allow_nan=False)+"\n",create)
    publish("corner_fallback.json",json.dumps(extra,indent=2)+"\n",create)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    run(p.parse_args().create)
