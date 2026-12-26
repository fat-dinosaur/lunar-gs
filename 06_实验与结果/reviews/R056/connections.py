"""E020 wiring checks on public source and geometry. No imports from production."""
import ast
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
from math import isfinite
from types import SimpleNamespace

from declarations import ORBIT, WINDOW, INPUT, LEVELS, fixed, orbit_geometry, rows
from frozen import METHODS, VIEWS, compare, require, sha
from layout import table
from preflight import PAIR, blobs, literal
from published import IMAGE, functions, sources


REV = "8b9cb33d8ae205338cbcf08f563dd67faefcd682"
BLIND = "05_算法代码/eimmart_blind/"
SIM = "04_月球数据/eimmart_sim/"
GATE = "E020.double-right.synthetic.1"
REFERENCES = [PAIR+k for k in ("sources.json","camera_sources.json","target.py","bindings.py","_frozen.py")]
REFERENCES += [ORBIT+"support.py",SIM+"camera.py",SIM+"plan.json"]
REFERENCES += [BLIND+k+".py" for k in ("seals","score","gate","nominal","predict")]


def definitions(raw,names,**context):
    pool = {n.name:n for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    ns = dict(context,require=require,__name__=__name__)
    block = ast.Module([pool[k] for k in names.split()],[])
    exec(compile(block,"<pure public interface>","exec"),ns)
    return SimpleNamespace(**{k:ns[k] for k in names.split()})


def dependencies(files):
    counts,used = {},set()
    for name,n,base in [("sources.json",23,"160d60a3c6e91cd8f9c3d805e95fd478dbb6d812"),
                        ("camera_sources.json",10,"122d5a80a7b3b86c77290e4a6548b6f2fdca7285")]:
        spec = json.loads(files[PAIR+name])
        deps = spec["sha256_lf"]
        require(len(deps)==n and spec["commit"]==base and not used.intersection(deps)
                and all(k.endswith(".py") for k in deps),"unexpected dependencies")
        for rev in (REV,base):
            blobs(files,rev,sorted(deps),{})
        require(all(sha(files[k].replace(b"\r\n",b"\n"))==v for k,v in deps.items()),name)
        used.update(deps)
        counts[name] = n
    target = files[PAIR+"target.py"]
    actual = functions(files[ORBIT+"runtime.py"])["pair"].args
    names = [a.arg for a in actual.args+actual.kwonlyargs]
    args = dict(zip(names,map(ast.literal_eval,actual.defaults+actual.kw_defaults),strict=True))
    require(args==dict(shared=None,solution="grail",timing="pds3",bus="v02",head="v07",engine="cspice")
            and names==["shared","solution","timing","bus","head","engine"] and len(actual.args)==4,
            "main camera signature")
    for raw,k,want in [(target,"DEFAULTS",args),(files[SIM+"camera.py"],"OPTIONS",dict(list(args.items())[1:]))]:
        call, = [f.value for f in ast.parse(raw).body if isinstance(f,ast.Assign) and
                 getattr(f.targets[0],"id",None)==k]
        require(call.func.id=="dict" and {x.arg:ast.literal_eval(x.value) for x in call.keywords}==want,k)
    require(literal(target,"ORBITS")==(14225,14227) and
            literal(files[PAIR+"bindings.py"],"PIDS")==tuple(VIEWS) and
            literal(target,"FILES")==(("-85","lro_sm_25_grgm900c_l600.bsp"),
                                       ("-85000","e020_v02.bc"),("-85610","lrolc_2012213_2012245_v07.bc")),
            "EIMMARTA target")
    return counts


def adapters(files):
    support,blind = files[ORBIT+"support.py"],files[BLIND+"seals.py"]
    keys = literal(support,"CENTER_KEYS")
    order = literal(support,"ORDER")
    module = definitions(support,"Window _nodes read_windows",dataclass=dataclass,LEVELS=LEVELS,
                         CENTER_KEYS=keys,ORDER=order,csv=csv,json=json,hashlib=hashlib)
    wins = module.read_windows(StringIO(files[WINDOW].decode("utf-8-sig")))
    image = definitions(files[IMAGE+"predict_track.py"],"approved_bounds",c=SimpleNamespace(require=require))
    centers = {r["window"]:(float(r["lon_e"]),float(r["lat_n"])) for r in table(files,"centers")}
    geometry = SimpleNamespace(catalog=lambda:(centers,None,None))
    selection = definitions(blind,"eligible_windows",isfinite=isfinite,json=json,geometry=geometry,
                            DEV_WINDOW=literal(blind,"DEV_WINDOW"))
    all_rows = rows(files[WINDOW])
    actual = selection.eligible_windows(all_rows)
    expected = {}
    for (site,win),r in zip(wins.items(),all_rows,strict=True):
        u,v = centers[site]
        metadata = dict(site=site,orbit=int(r["orbit"]),lon_E=u,lat_N=v)
        bounds = image.approved_bounds(metadata,win)
        require(site==r["site"] and bounds==json.loads(r["windows_64_m"]) and
                win.center_mask_64==r["center_mask_64"] and win.box_mask_64==r["box_mask_64"],"bounds")
        (a,b), = bounds
        if a < -4300 and b > 3450:
            expected[site] = bounds
    require(actual==expected and len(actual)==308 and list(wins)==list(centers),"candidate census")
    return dict(n=len(wins),order_sha256=order,eligible=len(actual))


def checks(files):
    blobs(files,REV,REFERENCES,{})
    horizontal = fixed(files)
    blind,camera = files[BLIND+"seals.py"],files[SIM+"camera.py"]
    plan = json.loads(files[SIM+"plan.json"])
    require(literal(blind,"SCHEMA")==literal(files[IMAGE+"contract.py"],"ARTIFICIAL")==GATE and
            literal(blind,"PIDS")==tuple(VIEWS)==tuple(plan["camera"]) and
            literal(blind,"SIX")+literal(blind,"EXTRA")==tuple(METHODS) and
            literal(blind,"DEV_WINDOW")==plan["development_site"]=="9686-279-3" and
            list(literal(blind,"BANDS"))==plan["stations"]["latitude_edges_deg"] and
            plan["held_count"]==5 and plan["stations"]["height_interval_m"]==[-4300,3450],
            "gate roles and scope")
    require(literal(blind,"WINDOWS_SHA")==literal(camera,"WINDOWS_SHA")==horizontal[WINDOW] and
            literal(blind,"INPUTS_SHA_LF")==literal(camera,"INPUTS_SHA")==sha(files[INPUT].replace(b"\r\n",b"\n")),
            "geometry declarations")
    deps = dependencies(files)
    windows = adapters(files)
    require(windows["eligible"]==orbit_geometry(files)["interval_eligible"],"eligibility mismatch")
    return dict(revision=REV,gate_schema=GATE,dependencies=deps,windows=windows,public_only=True,
                official_review=False,files={k:sha(files[k]) for k in REFERENCES})


if __name__=="__main__":
    compare("connections.json",checks(sources()))
