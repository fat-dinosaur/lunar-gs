"""Recreate the existing 223-pair discovery path before any point inquiry."""
from screen import HERE, RAW, K, discover, dist, need, json, save
from transport import digest, inventory

LOCK=json.loads((HERE/"exclusion.json").read_text("utf8"))
EXCLUDED=set(LOCK["orbit_exclusions"])
SOURCES=set(LOCK["observations_both_sides"])


def outside(x,y,radius=0.):
    return all(dist(x,y,u,v)>8 and dist(x,y,u,v)*K>radius+r
               for (u,v),r in zip(LOCK["centers_east_north"],LOCK["legacy_disk_km"],strict=True))


def queue(create=False):
    for name,rec in inventory().items():
        need(digest((RAW/name).read_bytes())==rec["sha256"],"different catalog")
    ranked,audit,other=discover(RAW,True)
    links={r["Name"]:(r["Image1"],r["Image2"]) for r in other}
    pool={(r["name"],r["ifpasp"]):r for r in audit}
    used=set(SOURCES)
    batch=[]
    for rank,r in enumerate(ranked,1):
        log=pool[r["name"],r["ifpasp"]]
        log["rank"]=rank
        images={r["image1"],r["image2"]}
        for name in filter(None,r["near"].split("|")):
            images.update(links[name])
        if rank in LOCK["catalog_rank_skip"] or not outside(r["x"],r["y"]):
            log["reason"]="previous area"
        elif images & used:
            log["reason"]="previous observation or related epoch"
        elif len(batch)>=LOCK["max_sites"]:
            log["reason"]="outside next batch"
        else:
            log["reason"]="batch"
            used.update(images)
            batch.append(dict(rank=rank,**r,exclude_observations="|".join(sorted(images))))
    need(len(audit)==223 and len(pool)==223 and batch,"ordering")
    save("discovery.csv",audit,create)
    save("queue.csv",batch,create)
    return batch


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    for v in queue(p.parse_args().create):
        print(v["rank"],v["name"],v["image1"],v["image2"],v["x"],v["y"])
