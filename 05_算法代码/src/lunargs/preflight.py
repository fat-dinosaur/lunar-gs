"""E005. Preflight a sealed list of beam centres, without decoding heights or NAC pixels."""
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from . import apollo
from .records import ROOT, digest, read_json, write_json, write_result

DATA = ROOT/"04_月球数据"
SPLIT = DATA/"independence"
COARSE = DATA/"coarse"
ALT = DATA/"altimetry"
LOCAL = ROOT/"local"
WEST, SOUTH = "west_lalt", "south_lola"


def table(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Target:
    role: str
    orbit: int
    record: int
    spot: int
    camera: str
    lon: float
    lat: float
    prior: bool

    @property
    def key(self):
        return f"{self.role}_{self.orbit}_{self.record}_{self.spot}"

    def request(self, cfg):
        return [self.camera,self.lon,self.lat,float(cfg["side_m"]),float(cfg["extra_m"])]


def lola_xy(stream, first, count, record, spot):
    """Strict subset of the PDS binary fields. After latitude comes radius."""
    if not first<=record<first+count or not 1<=spot<=5:
        raise ValueError("invalid shot address")
    stream.seek(256*(record-first)+40*spot)
    x,y = struct.unpack("<ii",stream.read(8))
    return x/1e7, y/1e7


def frozen_ids(path, expected):
    keys = [(r["role"],int(r["orbit"]),int(r["record"]),int(r["spot"]),r["pair"])
            for r in table(path)]
    encoded = json.dumps(sorted(keys),separators=(",",":")).encode()
    if hashlib.sha256(encoded).hexdigest()!=expected or len(set(keys))!=len(keys):
        raise ValueError("wrong role manifest")
    return sorted(k for k in keys if k[0]==SOUTH)


def targets(cfg):
    extent = read_json(SPLIT/"split.json")
    exposure = read_json(SPLIT/"exposure.json")
    roster = read_json(SPLIT/"coverage.json")
    if (exposure["shared_orbits"]!=cfg["former_exposure"]
            or roster["lola_ids_sha256"]!=cfg["roles_digest"]
            or set(extent["locked_orbits"])!={int(k) for k in cfg["south_counts"]}):
        raise ValueError("isolation roster mismatch")
    west = [Target(WEST,20080307,int(r["table_row"]),0,"LC",float(r["lon_e"]),
                   float(r["lat_n"]),bool(int(r["primary_ok11"]))) for r in table(SPLIT/"lalt.csv")]
    i,j = extent["lalt_table_rows_inclusive"]
    if ([t.record for t in west]!=list(range(i,j+1)) or len(west)!=cfg["n_west"]
            or sum(t.prior for t in west)!=cfg["west_prior_eligible"]):
        raise ValueError("west group mismatch")
    ids = frozen_ids(LOCAL/"lalt/roles.csv",cfg["roles_digest"])
    entries = {int(x["orbit"]):x for x in table(ALT/"manifest.csv")}
    south = []
    for orbit in sorted(extent["locked_orbits"]):
        item = entries[orbit]
        name = LOCAL/"altimetry"/Path(item["stem"]).name
        path = name.with_suffix(".dat")
        count,first = int(item["records"]),int(item["first_record"])
        if (digest(name.with_suffix(".lbl"))!=item["label_sha256"]
                or path.stat().st_size!=256*count or digest(path)!=item["range_sha256"]):
            raise ValueError("RDR bytes changed")
        selected = [k for k in ids if k[1]==orbit]
        sizes = [len(selected),len({k[2] for k in selected})]
        if sizes!=cfg["south_counts"][str(orbit)]:
            raise ValueError("changed orbit support")
        with path.open("rb",buffering=0) as f:
            for _, o, record, spot, side in selected:
                lon,lat = lola_xy(f,first,count,record,spot)
                camera = {"LL":"LC","RR":"RC"}[side]
                south.append(Target(SOUTH,o,record,spot,camera,lon,lat,True))
    all_targets = west+south
    if (len(south)!=len(ids) or len(south)!=exposure["n_south"]
            or len({t.key for t in all_targets})!=len(all_targets)):
        raise ValueError("noncanonical target set")
    return all_targets


def checked_sources(cfg):
    verification = read_json(COARSE/"verification.json")
    if (verification["bundle_sha256"]!=cfg["coarse_sha256"]
            or read_json(COARSE/"correction.json")["id"]!=cfg["planner"]):
        raise ValueError("unregistered camera plan")
    inputs = dict(verification["sources"])
    inputs.update(read_json(COARSE/"plan.json")["policy_sha256"])
    for path,sha in inputs.items():
        if digest(ROOT/path)!=sha:
            raise ValueError(f"changed source {path}")
    return [ROOT/k for k in inputs]+[COARSE/"verification.json",ALT/"manifest.csv"]+[
        SPLIT/f for f in ("lalt.csv","coverage.json","exposure.json")]


def image_box(api, cam, pts, bounds, guard):
    try:
        record = api.plan_view(cam,pts,bounds,guard,api.LINE_BIAS[cam.pid])
        return "ok",record["box"]
    except api.Reject as e:
        return e.code,e.details.get("box")


def check_one(api, cams, cfg, split, t):
    """Reproduce the exact geometric tests of a11_coarse, continuing on view 2."""
    guard = split["guard_m"]["LALT" if t.role==WEST else "LOLA"]+cfg["extra_m"]
    bounds = split[t.role]
    row = dict(case=t.key,role=t.role,orbit=t.orbit,record=t.record,spot=t.spot,
               camera=t.camera,exposed=int(t.orbit in cfg["former_exposure"]),
               prior=int(t.prior),status="ok" if t.prior else "prior_footprint",
               geometry="ok",view0=None,view1=None)
    for i in (0,1):
        row.update({f"{v}{i}":None for v in ("west","east","south","north","width_m")})
    try:
        axis = api.pb.geocentric(t.lat,t.lon,1.)
        api.contain(bounds,axis,guard,"centre_split")
        pts = api.planning_points(api.build.basis(axis),cfg["side_m"],bounds,guard)
        for i,prefix in enumerate(api.P["scene_prefix"]):
            code,box = image_box(api,cams[prefix+t.camera],pts,bounds,guard)
            row["view"+str(i)] = code
            if box:
                for name,value in zip(("west","east","south","north"),box,strict=True):
                    row[name+str(i)] = float(value)
                row["width_m"+str(i)] = float(np.deg2rad(box[1]-box[0])*
                    (api.R+split["planning_height_m"])*np.cos(np.deg2rad(t.lat)))
            if code!="ok" and row["geometry"]=="ok":
                row["geometry"] = f"view{i}_"+code
    except api.Reject as e:
        row["geometry"] = e.code
    if row["prior"]:
        row["status"] = row["geometry"]
    return row


def counts(rows):
    valid = [r for r in rows if r["status"]=="ok"]
    return dict(n=len(rows),prior=sum(r["prior"] for r in rows),eligible=len(valid),
                frames=len({(r["orbit"],r["record"]) for r in valid}),
                failures=dict(Counter(r["status"] for r in rows if r["status"]!="ok")),
                geometry=dict(Counter(r["geometry"] for r in rows)))


def summarize(rows,cfg,split):
    if len({r["case"] for r in rows})!=len(rows):
        raise ValueError("duplicate target")
    west = [r for r in rows if r["role"]==WEST]
    south = [r for r in rows if r["role"]==SOUTH]
    tracks = {str(o):counts([r for r in south if r["orbit"]==o]) for o in split["locked_orbits"]}
    w,s = counts(west),counts(south)
    if (w["n"]!=cfg["n_west"] or w["prior"]!=cfg["west_prior_eligible"]
            or s["n"]!=sum(x[0] for x in cfg["south_counts"].values())
            or w["n"]+s["n"]!=len(rows)):
        raise ValueError("incomplete parties")
    enough = [int(o) for o,d in tracks.items() if d["frames"]>=split["min_frames_per_south_orbit"]]
    others = [o for o in enough if o not in cfg["former_exposure"]]
    return dict(independent=False,stage="geometry",west=w,south=s,orbits=tracks,
                enough_frames=sorted(enough),unexposed_here=sorted(others),
                west_minimum=w["eligible"]>=split["min_west_spots"],
                south_minimum=len(enough)>=split["min_south_orbits"],
                south_after_audit=len(others)>=split["min_south_orbits"])


def export_jobs(cfg,sites,rows,out):
    exports = {}
    for role in cfg["order"]:
        items = [(t,r) for t,r in zip(sites,rows,strict=True) if t.role==role]
        if any(t.key!=r["case"] for t,r in items):
            raise ValueError("unaligned job key")
        blocks = [t.request(cfg) for t,r in items if r["status"]=="ok"]
        if len({tuple(b) for b in blocks})!=len(blocks):
            raise ValueError("duplicated coordinates")
        job = dict(role=role,bundle_sha256=cfg["coarse_sha256"],blocks=blocks)
        path = out/(role+".json")
        if path.exists() and read_json(path)!=job:
            raise ValueError("prior job roster disagrees")
        write_json(path,job)
        exports[role] = digest(path)
    return exports


def run(cfg, out):
    import spiceypy
    sources = checked_sources(cfg)
    sites = targets(cfg)
    api = apollo.adapter(COARSE,"a11_coarse")
    if api.bundle_sha256()!=cfg["coarse_sha256"]:
        raise ValueError("wrong camera implementation")
    split = read_json(SPLIT/"split.json")
    rows = []
    with api.cameras(LOCAL) as cams:
        for i,t in enumerate(sites,1):
            rows.append(check_one(api,cams,cfg,split,t))
            if i==cfg["n_west"] or i%50==0:
                print(i,len(sites),flush=True)
    summary = summarize(rows,cfg,split)
    summary["jobs"] = export_jobs(cfg,sites,rows,Path(out))
    write_result(cfg,rows,summary,out,["preflight.py","apollo.py",*sources],
                 extra=dict(spiceypy=spiceypy.__version__,read_nac_pixels=False,
                            decoded_altitudes=False))
    return rows,summary
