"""Load the exact R056/R041 review, never an image or delivery implementation."""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "e2068afedd20cc6e929904ef74a60cdbdd84e6f8"
PROTOCOL_REV = "578bdefd6b7732964625d3591d4a75f8e5abb4fc"
REF = "06_实验与结果/reviews/R056/"
PROTO = "06_实验与结果/protocols/E022.json"
PLAN = "06_实验与结果/protocols/E022_实施.md"
SCHEMA = "E022.image-only.1"
GATE = "E022.paired.synthetic.1"
MODULES = "frozen layout published declarations preflight connections review".split()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value):
    need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "digest")
    return value


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def fingerprint(obj):
    return sha(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,
                          separators=(",",":")).encode())


def parse(raw):
    def distinct(pairs):
        need(len(dict(pairs))==len(pairs),"duplicate JSON key")
        return dict(pairs)
    need(type(raw) is bytes and 0<len(raw)<8_000_000,"JSON byte length")
    value = json.loads(raw.decode("utf8"),object_pairs_hook=distinct)
    encode(value)  # Nonfinite values are forbidden even in extensions.
    return value


def blobs(revision,names):
    need(re.fullmatch("[a-f0-9]{40}",revision) and
         len(names)==len(set(k.casefold() for k in names)),"revision or duplicates")
    for k in names:
        need(k.startswith(("04_月球数据/","05_算法代码/",REF,"06_实验与结果/protocols/"))
             and not set(k.split("/")) & {"",".","..","local"}
             and not any(c in k for c in "\\:\r\n") and all(s==s.rstrip(". ") for s in k.split("/")),
             "nonpublic source")
    request = "".join(revision+":"+k+"\n" for k in names).encode()
    cmd = ["git","--no-replace-objects","--no-lazy-fetch","cat-file","--batch"]
    reply = io.BytesIO(subprocess.check_output(cmd,cwd=ROOT,input=request))
    result = {}
    for k in names:
        _,kind,n = reply.readline().split()
        value = reply.read(int(n))
        need(kind==b"blob" and reply.read(1)==b"\n" and value==(ROOT/k).read_bytes(),
             "public source or checkout drift "+k)
        result[k] = value
    need(not reply.read(1),"extra source")
    return result


@contextmanager
def reference():
    names = [REF+k+".py" for k in MODULES]+[REF+k+".json" for k in
             ("preflight","pins","connections","release","horizontal")]+[PROTO]
    bound = blobs(BASE,names) | blobs(PROTOCOL_REV,[PLAN])
    saved = {k:sys.modules[k] for k in MODULES if k in sys.modules}
    try:
        old = SimpleNamespace()
        for name in MODULES:
            code = REF+name+".py"
            mod = ModuleType(name)
            mod.__file__ = str(ROOT/code)
            sys.modules[name] = mod
            exec(compile(bound[code],mod.__file__,"exec"),vars(mod))
            setattr(old,name,mod)
        files,old_pins,old_audit = old.preflight.inventory()
        need(encode(old_audit)==bound[REF+"preflight.json"],"R056 preflight")
        need(bound[PROTO]==encode(parse(files[old.published.PROTOCOL]) | dict(id="E022")),
             "protocol beyond experiment ID")
        files.update(bound)
        with old.frozen.portable(files) as m:
            stations,geometry = old.layout.roster(files,m)
            need(encode(geometry)==bound[REF+"horizontal.json"],"horizontal population")
            spots = old.layout.table(files,"spots")
            individual = [p["local_id"] for p in spots]
            need(len(individual)==len(set(individual))==3374 and
                 individual==[k for s in stations for k in s["position"]["point_keys"]],
                 "ordered eligibility roster")
            need([s["position"]["site"] for s in stations]==
                 [r["site"] for r in old.declarations.rows(files[old.declarations.WINDOW])],
                 "window ordering")
            m.identity.SCHEMA = m.synthetic.SCHEMA = SCHEMA
            # R056's examine() inherits the study label, not the arithmetic.
            old.review.SCHEMA = SCHEMA
            yield SimpleNamespace(old=old,m=m,stations=stations,files=files,keys=individual,
                                  old_pins=old_pins,geometry=geometry,
                                  lineage={k:sha(v) for k,v in bound.items()})
    finally:
        for name in MODULES:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name,None)
