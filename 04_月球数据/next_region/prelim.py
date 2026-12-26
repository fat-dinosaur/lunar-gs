"""A serial discovery pass. Stops for adjudication at any plausible eight-track site."""
from catalog import queue, EXCLUDED
from scenes import inspect
from gds import job,bounds
from tracks import passes,qualify


def capture(r,online=False):
    rank=r["rank"]
    cams,bands,issues,radius=inspect(r,online)
    info=dict(rank=rank,site=r["name"],xy=[r["x"],r["y"]],km=radius,
              observations=r["exclude_observations"].split("|"),
              camera_orbits=sorted({a["orbit"] for a in cams}),
              sides={s:{key:v for key,v in b.items() if key!="inner"} for s,b in bands.items()},
              omitted=issues,all_query_orbits=[])
    print(rank,r["name"],list(bands),issues,flush=True)
    from related import extra
    related,unresolved,clash=extra(r,online)
    info.update(related_orbits=related,unresolved=unresolved)
    if clash:
        info["stop"]="related epoch orbit conflict "+str(clash)
        return info,cams,[],{}
    if not bands:
        info["stop"]="no verified stereo"
        return info,cams,[],{}
    try:
        box=bounds(bands)
        info["west_east_south_north"]=box
        jid,count=job(rank,box,online)
        info.update(job=jid,count=count)
        g=passes(rank,box) if count else {}
    except Exception as exc:
        info["stop"]=str(exc) if isinstance(exc,ValueError) else type(exc).__name__
        print("pending",info["stop"],flush=True)
        return info,cams,[],{}
    info["all_query_orbits"]=sorted(g)
    collisions=sorted(EXCLUDED.intersection(g))
    if collisions:
        info["stop"]="whole-orbit conflict "+str(collisions)
        print(info["stop"],flush=True)
        return info,cams,[],{}
    logs=[]
    candidates={}
    for s,b in bands.items():
        rows,pool=qualify(r,g,b,info["camera_orbits"])
        logs.extend(dict(rank=rank,side=s,**v) for v in rows)
        candidates[s]=(b,pool)
        info["sides"][s]["eligible"]=sorted(pool)
        print(s,len(pool),sorted(pool),flush=True)
    return info,cams,logs,candidates


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--online",action="store_true")
    a=p.parse_args()
    for r in queue():
        info,_,_,candidates=capture(r,a.online)
        if any(len(pool)>=8 for b,pool in candidates.values()) or "stop" in info:
            break
