"""Public source and declaration inventory. Never attempt to open an asset, a job or a gate file."""
import ast
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
import subprocess

from declarations import ORBIT, fixed, instruments
from frozen import GEO, HERE, ROOT, SCHEMA, VIEWS, OLD, REV as REGION_REV, compare, encode, require, sha
from published import IMAGE, PROTOCOL, migrate, protocol, sources


STAGE = "05_算法代码/eimmart_stage/"
PAIR = "05_算法代码/eimmart_pair/"
RUNTIME = "local/pkg/Lib/site-packages/spiceypy/"
NAMES = ("INTERFACE.md","history.py","prediction_stage.py","sensor.py","whitelist.json")


def git(*args,data=None):
    return subprocess.check_output(["git","--no-replace-objects","--no-lazy-fetch",*args],
                                   cwd=ROOT,input=data)


def public_path(k):
    p = PurePosixPath(k)
    require((k.startswith(("04_月球数据/","05_算法代码/")) or k==PROTOCOL) and p.as_posix()==k and
            ".." not in p.parts and not any(c in k for c in ":\\\r\n") and
            not any(t.endswith((" ",".")) for t in p.parts),"public source only")
    return k


def blobs(files,rev,names,history):
    refs = [(rev,public_path(k)) for k in names]
    for label in history:
        old,k = label.split(":",1)
        require(re.fullmatch("[a-f0-9]{40}",old) and k in names,"unexpected historical path")
        refs.append((old,public_path(k)))
    query = "".join(f"{v}:{k}\n" for v,k in refs).encode()
    data = BytesIO(git("cat-file","--batch",data=query))
    for v,k in refs:
        oid,kind,n = data.readline().split()
        raw = data.read(int(n))
        require(kind==b"blob" and data.read(1)==b"\n","not an ordinary source")
        if v==rev:
            require(raw==files.setdefault(k,raw)==(ROOT/k).read_bytes(),"source drift "+k)
        else:
            require(oid.decode()==history[v+":"+k] and files[k]==raw,"history object "+k)
    require(not data.read(1),"unexpected public file count")


def literal(raw,key):
    node, = [x.value for x in ast.parse(raw).body if isinstance(x,ast.Assign)
             and getattr(x.targets[0],"id",None)==key]
    return ast.literal_eval(node)


def dependencies(files,src):
    counts = {}
    for name in ("sources.json","camera_sources.json"):
        obj = json.loads(files[PAIR+name])
        deps = obj["sha256_lf"]
        require(deps and all(src.get(k)==h for k,h in deps.items()),"solver dependency "+name)
        counts[name] = len(deps)
    return counts


def assets(files,white):
    labels = instruments(files)
    runtime = {k:v for k,v in white["inputs"].items() if k.startswith(RUNTIME)}
    require(len(runtime)==10 and all(re.fullmatch("[0-9a-f]{64}",v) for v in runtime.values())
            and labels|runtime==white["inputs"] and len(set(map(str.casefold,white["inputs"])))==28,
            "source or runtime declaration")
    return labels|runtime


REV = "9695b6c07f5d6b503ead7c61a1117e662bd7ce61"
WHITE_SHA = "2c6a822d3952dfbd1b40e9c3b360a0d58258c8640880183bf32e5c664604348d"


def inventory():
    return _verify(REV,WHITE_SHA)


def _verify(rev,white_sha):
    from connections import checks, GATE
    files = sources(latest=True)
    horizontal = fixed(files)
    protocol(files)
    migrate(files)
    actors = checks(files)
    require(encode(actors)==(HERE/"connections.json").read_bytes(),"public interfaces")
    raw = git("cat-file","blob",rev+":"+STAGE+"whitelist.json")
    require(sha(raw)==white_sha,"unregistered stage declarations")
    white = json.loads(raw)
    require(encode(white)==raw and not white["at_freeze"],"noncanonical or unfinished source list")
    names = sorted([*white["fixed"],PROTOCOL,*(STAGE+n for n in NAMES)])
    require(len(names)==len(set(map(str.casefold,names)))==79 and len(white["fixed"])==73,
            "duplicate or missing source")
    parent,child = white["ancestry"]
    require(child==REGION_REV and len(white["objects"])==13 and
            git("rev-list","--parents","-n","1",child).decode().split()==[child,parent],
            "handoff history")
    blobs(files,rev,names,white["objects"])
    src = {k:sha(files[k]) for k in names}
    require(all(src[k]==v for k,v in white["fixed"].items()) and
            all(k in src for k in [*GEO,*(IMAGE+f+".py" for f in
                ("contract","predict_track","delivery","observables"))]),"fixed source")
    source = files[STAGE+"prediction_stage.py"]
    for k,v in dict(SCHEMA=SCHEMA,NAMES=NAMES,CODE=STAGE,PIDS=tuple(VIEWS),PINS_SHA=white_sha,
                    GATE_FIELDS={"summary","summary_sha256","prediction_sha256"},PROTOCOL=PROTOCOL).items():
        require(literal(source,k)==v,"stage field "+k)
    require(any(isinstance(f,ast.FunctionDef) and f.name=="read_windows" for f in
                ast.parse(files[ORBIT+"support.py"]).body),"missing window adapter")
    require(literal(source,"ARTIFICIAL")==GATE and literal(source,"PRIMARY")==
            dict(grail="lro_sm_25_grgm900c_l600.bsp",v02="e020_v02.bc",v07="lrolc_2012213_2012245_v07.bc"),
            "stage gate and main solution")
    inputs = assets(files,white)
    prior = json.loads(files[OLD+"pins.json"])["inputs"]
    require({k:v for k,v in prior.items() if k.startswith(RUNTIME)}==
            {k:v for k,v in inputs.items() if k.startswith(RUNTIME)},"runtime inventory")
    deps = dependencies(files,src)
    require(deps==actors["dependencies"] and len(inputs)==28,"dependency counts")
    pins = dict(image=rev,files=src,inputs=inputs)
    audit = dict(revision=rev,allowlist_sha256=white_sha,source_count=len(src),
                 asset_count=len(inputs),gate_schema=literal(source,"ARTIFICIAL"),
                 dependencies=deps,sources_sha256=sha(encode(src)),assets_sha256=sha(encode(inputs)),
                 declarations=horizontal,history_count=len(white["objects"]),pins_sha256=sha(encode(pins)),
                 interface_sha256=sha(encode(actors)),stage_keys={STAGE+n:src[STAGE+n] for n in NAMES},
                 assets_opened=False,stage_executed=False,official_review=False)
    return files,pins,audit


if __name__=="__main__":
    files,pins,audit = inventory()
    compare("preflight.json",audit)
