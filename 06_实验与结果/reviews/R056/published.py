"""Read only fixed public sources. No image, stage, seal or job path."""
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import re
import subprocess
from types import SimpleNamespace

from frozen import (HERE, ROOT, MODEL, DOMAINS, IDS, METHODS, REGION, SCHEMA, TRACKS,
                    VIEWS, encode, require, sha, snapshot)
from layout import table


IMAGE = "05_算法代码/eimmart_image/"
PROTOCOL = "06_实验与结果/protocols/E020.json"
RELEASE = "39db43efc176a43888f052d196c0afd53c53e5a649ff4f5b1bb48d2c1de1a5a2"
EXPECTED = dict(SCHEMA=SCHEMA, ARTIFICIAL="E020.double-right.synthetic.1",
                METHODS=tuple(METHODS), MASKS=tuple(DOMAINS), PIDS=tuple(VIEWS),
                SIZES=dict(zip(DOMAINS,(10,10,6))), COUNT=364, TRACKS=13, BEAMS=3374,
                FRAMES=883, SAME=5648, CROSS=8179,
                MAP_FILES={"receipt.json","maps.npz","pressure.npz"})


TRACK_PATCH = "ee27f7f63f65ee79f65889987aaaa735d2901818"
TRACK_SHA = "df6389c1299fca646cc17e19f5cf5cd4906940371e3e2fe2d5e5d2f7cb5cbb16"


def sources(*,latest=False):
    files = snapshot()
    raw = (HERE/"release.json").read_bytes()
    require(sha(raw)==RELEASE,"unregistered source release")
    for rev,paths in json.loads(raw).items():
        for name,digest in paths.items():
            body = subprocess.check_output(["git","--no-replace-objects","--no-lazy-fetch",
                                             "cat-file","blob",rev+":"+name],cwd=ROOT)
            require(sha(body)==digest,"unexpected published source "+name)
            if name==IMAGE+"predict_track.py":
                patched = subprocess.check_output(["git","--no-replace-objects","--no-lazy-fetch",
                                                  "cat-file","blob",TRACK_PATCH+":"+name],cwd=ROOT)
                intended = body.replace(b"with model.rt.pair() as cams:",
                                        b"with sensor.main_pair(model.rt, spiceypy) as cams:").replace(
                    b'    c.require(spiceypy.ktotal("ALL") == 0, "camera context was not closed")\n',b"")
                require(sha(patched)==TRACK_SHA and intended==patched==(ROOT/name).read_bytes(),
                        "unregistered change to camera context")
                files[name] = patched if latest else body
            else:
                require(body==(ROOT/name).read_bytes()==files.setdefault(name,body),"version drift "+name)
    return files


def protocol(files):
    p = json.loads(files[PROTOCOL])
    # Positive differences point to the candidate. The last four directions are fixed
    # by the implementation note, including the existing traditional vs p_gs row.
    pairs = [("prior","gs")]+[(k,"p_gs") for k in
            ("prior","p_direct","p_inverse","gs","traditional","stereo")]+[
            ("traditional","gs"),("prior","traditional"),("traditional","stereo")]
    contrasts = [dict(comparator=a,candidate=b,mask="common" if i else "common6")
                 for i,(a,b) in enumerate(pairs)]
    spec = dict(id="E020",version=1,kind="observation",independent=False,location="EIMMARTA",
                camera="R/R GRAIL GRGM900C L600 bus v02 PDS3 -X", frame="MOON_ME_DE421",
                orbits=list(TRACKS),required_orbits=13,sites=364,frames=883,beams=3374,
                same=5648,cross=8179,methods=METHODS,selection_plan=REGION+"PLAN.md",
                roles=dict(evaluation=VIEWS+[f"LOLA-orbit-{k}" for k in TRACKS]),
                axes=["south","east"],grid=[129,129],step_m=1.5,nominal_disk_m=5,
                radius_m=1737400,exclusion_m=76000,pressure_radius_m=[3,6],channel_m=[.5,1],
                cap_m=[1,5,20],gain_gt_m=.01,leave_one_gt_m=0.,minimum_coverage=.5,
                primary="R(prior) - R(gs), common6 D5 same-frame reference service, cap=cost=5 m",
                contrasts=contrasts)
    require(encode(spec)==encode(p),"E020 protocol or contrast drift")
    return sha(files[PROTOCOL])


def functions(raw):
    return {f.name:f for f in ast.parse(raw).body if isinstance(f,ast.FunctionDef)}


def migrate(files):
    """All other top-level function trees must be identical to the R041-era interface."""
    changes = {"contract":["read_seal"],"delivery":[],"observables":["_rows","catalog"],
               "predict_track":["issue","run"],"verify_public":["support"]}
    counts = {}
    for module,expected in changes.items():
        old,new = [functions(files[d+module+".py"]) for d in (MODEL,IMAGE)]
        require(old.keys()==new.keys(),"function inventory "+module)
        changed = sorted(k for k in new if ast.dump(old[k])!=ast.dump(new[k]))
        require(changed==expected and all(ast.dump(old[k].args)==ast.dump(new[k].args) for k in new),
                "migration scope "+module)
        counts[module] = dict(total=len(new),changed=changed)
    return counts


def isolated(files):
    """Only pure public functions and in-memory rows for cross-checking. No I/O definitions."""
    raw = files[IMAGE+"contract.py"]
    constants = {}
    for stmt in ast.parse(raw).body:
        if isinstance(stmt,ast.Assign):
            target, = stmt.targets
            if isinstance(target,ast.Tuple):
                constants.update(zip([f.id for f in target.elts],ast.literal_eval(stmt.value),strict=True))
            elif target.id in EXPECTED:
                constants[target.id] = ast.literal_eval(stmt.value)
    require(constants==EXPECTED,"image names or denominators")
    def extract(source,names,ns):
        pool = functions(source)
        body = [pool[name] for name in names.split()]
        exec(compile(ast.Module(body=body,type_ignores=[]),"<public in-memory functions>","exec"),ns)
        ns.pop("__builtins__")
        return SimpleNamespace(**ns)
    c = extract(raw,"require sha pin encode binding vector verify_receipt",
                dict(**constants,KEYS=tuple(IDS),re=re,math=math,hashlib=hashlib,json=json))
    def rows(name):
        require(name in {"centers","spots","edges"},"non-public source")
        return table(files,name)
    obs = extract(files[IMAGE+"observables.py"],"catalog positions",
                  dict(**vars(c),lru_cache=lru_cache,Counter=Counter,defaultdict=defaultdict,
                       _rows=rows,Fraction=Fraction))
    summary = extract(files[IMAGE+"verify_public.py"],"state support",
                      dict(c=c,Counter=Counter,Fraction=Fraction,defaultdict=defaultdict,math=math,
                           STATES=("refused","fixed_missing","lost_at_six","lost_at_ten","full_ten"),
                           read_geometry=lambda _: [rows(n) for n in ("centers","spots","edges")]))
    return c,obs,summary


def crosscheck(files,stations):
    revision = protocol(files)
    scope = migrate(files)
    c,obs,summary = isolated(files)
    positions = [s["position"] for s in stations]
    require(encode(obs.positions())==encode(positions),"published position disagreement")
    _,beams,same = obs.catalog()
    for s in stations:
        key = s["position"]["site"]
        labels = {k:(v["record"],v["spot"],v["lon_E"],v["lat_N"]) for k,v in s["beams"].items()}
        require(beams[key]==labels,"point identity")
        groups = list(dict.fromkeys(row[0] for row in labels.values()))
        order = sorted(same[key],key=lambda edge:groups.index(labels[edge[0]][0]))
        require(order==[(e["key_a"],e["key_b"],e["bin15"],e["inv_weight"]) for e in s["edges"]],
                "edge order, bin or denominator")
    return c,summary,dict(release_sha256=RELEASE,protocol_sha256=revision,scope=scope,
                          contract_sha256=sha(files[IMAGE+"contract.py"]))
