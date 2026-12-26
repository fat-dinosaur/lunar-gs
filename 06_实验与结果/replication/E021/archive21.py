"""Fast E021 public replay. No original run tree and no fitting in the archive path."""
import csv
from hashlib import file_digest, sha256
import hmac
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORD = ROOT/"06_实验与结果/records/E021"
ASSET = ROOT/"local/replication/E021/proofs21.zip"
DEV = bytes(range(32))
N = 32
MEMBER = "predictions.jsonl"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _ids(master, count):
    # Texture identity is inherited from psf_pairs, not a new independent affine-arm ID.
    domain = b"E018/psf_pairs/v1/"
    return ["texture-"+str(int.from_bytes(sha256(domain+i.to_bytes(8,"big")+master).digest(),"big"))
            for i in range(count)]


def _seed(disclosure):
    seed = bytes.fromhex(disclosure["seed_hex"])
    _require(len(seed)==32 and seed.hex()==disclosure["seed_hex"] and seed!=DEV, "disclosure")
    return seed


def nameplate():
    """Only after public disclosure. No seed or asset access at module import."""
    master = _seed(json.loads((HERE/"reveal.json").read_bytes()))
    return dict(id="E021", kind="simulation", version=1, unit="paired texture group",
                record_type="retrospective index of the registered generator and decisions",
                registration="06_实验与结果/protocols/E021_实施.md",
                roles=dict(development=_ids(DEV,4), evaluation=_ids(master,N)),
                groups=N, requests=432*N, primary_requests=2*24*N, primary_per_arm=24*N,
                empirical_threshold=24, arms=["control","corner","random"], windows=[4,8],
                sigma=.75, box=1., gain=[.75,1.25], bias=[-.125,.125])


def _lines(stream, lock, count):
    from common21 import pin
    _require(lock["asset"] in (ASSET.name,"E021/"+ASSET.name,ASSET.relative_to(ROOT).as_posix()),
             "unexpected proof asset name")
    size, length = lock["bytes"],lock["jsonl_bytes"]
    _require(type(size) is type(length) is int and 0<size<=256*1024**2 and
             0<length<=256*1024**2, "archive size")
    _require(stream.seek(0,2)==size, "zip length")
    stream.seek(0)
    _require(file_digest(stream,"sha256").hexdigest()==pin(lock["zip_sha256"]), "zip digest")
    stream.seek(0)
    h = sha256()
    total = 0
    with ZipFile(stream) as archive:
        _require(archive.namelist()==[MEMBER], "single predictions.jsonl required")
        member = archive.infolist()[0]
        _require(member.orig_filename==MEMBER and member.file_size==length and not member.flag_bits & 1,
                 "unexpected member")
        with archive.open(member) as f:
            for _ in range(count):
                raw = f.readline(65537)
                _require(1<len(raw)<=65536 and raw.endswith(b"\n") and b"\r" not in raw,
                         "short, oversized or non-LF record")
                total += len(raw)
                h.update(raw)
                yield raw
            _require(not f.read(1), "extra record or trailing bytes")
    _require(total==length and h.hexdigest()==pin(lock["jsonl_sha256"]), "JSONL digest")


def _bindings(files, dev, groups):
    """Rebind public source, environment, commitment and seal before reconstructing any world."""
    import custody21 as c
    from common21 import encode, obj, pin, population, sha
    count = population(dev,groups)
    a,seal = obj(files["input"]),obj(files["prediction"])
    _require(files["freeze"]==c.frozen(dev=dev), "source or environment drift")
    _require(a["freeze"]==sha(files["freeze"]) and a["dev"] is dev and
             type(a["groups"]) is int and a["groups"]==groups, "registration")
    if dev:
        master = DEV
        _require(a["commitment"] is None, "development must not reuse a formal lock")
    else:
        master = _seed(obj(files["reveal"]))
        _require(files["commitment"]==c._commitment(a["freeze"],sha(master)) and
                 a["commitment"]==sha(files["commitment"]), "wrong commitment")
        _require(files["reveal"]==c._disclosure(sha(files["input"]),sha(files["prediction"]),a,master),
                 "disclosure binding")
    _require(a["seed_sha256"]==sha(master), "seed digest")
    entries = seal["predictions"]
    _require(type(entries) is dict and list(entries)==[f"{j:05d}" for j in range(1,count+1)],
             "wrong IDs or population")
    for signature in entries.values():
        pin(signature)
    _require(files["prediction"]==encode(dict(schema="E021.prediction.1",job_sha256=a["job"],
             dev=dev,groups=groups,image_sha256=a["image"],predictions=entries)), "wrong ledger")
    return master,a,entries


def _regenerate(master, a, original):
    """Stream the truth serialization and independently rebuild the two anonymous binary files."""
    import numpy as np
    import custody21 as c
    from common21 import encode, packed, sha
    from psf_affine_worlds.custody import _group
    from psf_affine_worlds.public import VERSION, manifest
    dev, groups = a["dev"],a["groups"]
    prefix = f"{VERSION}/order/{'dev' if dev else 'formal'}/{groups}/".encode("ascii")
    h = sha256()
    worlds,ranks = {},[]
    for g in range(groups):
        for k,row in enumerate(_group(master,g)):
            _require((row["group"],row["case"])==(g,k) and k<216, "world identity")
            h.update(encode({name:v.tolist() if isinstance(v,np.ndarray) else v for name,v in row.items()}))
            worlds[g,k] = row
            for m in (4,8):
                tag = hmac.new(master,prefix+bytes((g,k,m)),sha256).digest()
                ranks.append((tag,g,k,m))
    _require(len(worlds)==216*groups and len({t[0] for t in ranks})==432*groups, "missing/duplicate rank")
    mapping,index,data = {},bytearray(),bytearray()
    records = {}
    for j,(_,g,k,m) in enumerate(sorted(ranks),1):
        key = f"{j:05d}"
        mapping[key] = dict(group=g,case=k,m=m)
        r = worlds[g,k]
        ix = slice(8-m,9+m)
        payload = packed(r["y"][ix],r["z"][ix],r["eps"])
        index.extend(j.to_bytes(2,"little")+bytes([2*m+1]))
        data.extend(payload)
        records[key] = (dict(r,m=m),payload)
    image = sha(manifest(dev,index,data))
    private = sha(encode(dict(version=VERSION,dev=dev,group_count=groups,image_pin=image,
            files={"seed.bin":sha(master),"worlds.jsonl":h.hexdigest(),"mapping.json":sha(encode(mapping))})))
    job = sha(c._job(dev,groups,image))
    rebuilt = c._input(dev,groups,private,image,job,sha(master),a["freeze"],a["commitment"])
    _require(rebuilt==original, "regenerated input bytes")
    return records


def _audit(files, archive, lock, *, dev, groups):
    # The controller imported by _bindings installs the frozen package roots.
    master,a,entries = _bindings(files,dev,groups)
    import predict21 as p
    import score21 as s
    from common21 import encode, sha
    truth = _regenerate(master,a,files["input"])
    rows,seen = [],{}
    for key,raw in zip(entries,_lines(archive,lock,len(entries)),strict=True):
        _require(sha(raw)==entries[key], "changed prediction "+key)
        t,payload = truth.pop(key)
        record = p.recheck(raw,payload)  # A rebuilt, B proof replayed, exact joint and input checked
        _require(seen.setdefault(sha(payload),entries[key])==entries[key],"inconsistent duplicate")
        rows.append(s.assess(key,record,t))
        if len(rows)%1024==0:
            print("E021 verified",len(rows),flush=True)
    _require(not truth, "missing request")
    rows.sort(key=lambda r:(r["group"],r["case"],r["m"]))
    totals = [s.group_result(g,[r for r in rows if r["group"]==g]) for g in range(groups)]
    scores = {"requests.csv":s.csv(rows), "groups.csv":s.csv(totals),
              "summary.json":encode(s.summary(rows,totals,dev))}
    receipt = encode(dict(input=sha(files["input"]),prediction=sha(files["prediction"]),
                          files={k:sha(v) for k,v in scores.items()}))
    _require(receipt==files["receipt.json"], "different receipt")
    for name,data in scores.items():
        _require(data==files[name], "different "+name)
    _require(scores["groups.csv"]==files["trials.csv"], "trials must equal groups")
    return dict(scores, **{"trials.csv":scores["groups.csv"],"receipt.json":receipt})


def _runtime():
    sys.path[:0] = [str(HERE),str(HERE.parent),str(ROOT/"05_算法代码/src")]
    from common21 import isolated
    isolated()


def _published(target, cfg_pin):
    _runtime()
    from common21 import obj, put, read, sha, encode, tree
    from lunargs.records import config, verify_record
    from tabular import restore

    cfg = nameplate()
    _require(sha(encode(cfg))==cfg_pin and encode(cfg)==encode(config("E021")), "wrong E021 index")
    record = tree(RECORD)
    # Never follow an archive manifest into an original run tree.
    for rel in json.loads(read(record/"manifest.json"))["inputs"]:
        path = (ROOT/rel).resolve()
        _require(path.is_relative_to(ROOT) and (not path.is_relative_to(ROOT/"local") or path==ASSET),
                 "non-public manifest dependency")
    _require(verify_record(record)["rows"]==N, "manifest population")
    files = {k:read(HERE/(k+".json")) for k in ("freeze","commitment","input","prediction","reveal")}
    files.update({name:read(record/name) for name in ("groups.csv","summary.json","receipt.json","trials.csv")})
    tables = {"requests.csv":obj(files["receipt.json"])["files"]["requests.csv"]}
    files.update(restore(HERE/"raw_tables",tables))
    lock = json.loads(read(HERE/"proofs.json",16384))
    _require(ASSET.resolve()==ASSET and ASSET.is_file(), "missing or linked E021 proof asset")
    with ASSET.open("rb") as archive:
        results = _audit(files,archive,lock,dev=False,groups=N)
    target = Path(target)
    target.mkdir(parents=True,exist_ok=True)
    tree(target)
    for name,data in results.items():
        put(target/name,data)


def replay(cfg, target):
    """Archive integration. One serial isolated interpreter even under a non-isolated outer CLI."""
    target = Path(target).resolve()
    _require(not target.is_relative_to(RECORD) and not target.is_relative_to(HERE),
             "use a separate output directory")
    expected = nameplate()
    body = json.dumps(cfg,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n"
    _require(cfg==expected, "wrong E021 nameplate")
    signature = sha256(body.encode("ascii")).hexdigest()
    subprocess.run([sys.executable,"-I","-B",str(HERE/"archive21.py"),"published",signature,str(target)],
                   cwd=ROOT,check=True)
    rows = list(csv.DictReader(StringIO((target/"trials.csv").read_text("ascii"))))
    return rows,json.loads((target/"summary.json").read_bytes())


def _dev_test():
    """A complete one-group analogue in memory. Never opens published experiment artifacts."""
    _runtime()
    from contextlib import redirect_stdout
    from time import perf_counter
    from unittest.mock import patch
    from zipfile import ZIP_DEFLATED
    import custody21 as c
    import predict21 as p
    import score21 as s
    from common21 import encode, obj, packed, sha
    from psf_affine_worlds.custody import _materialize
    started = perf_counter()
    hidden,public,truth = _materialize(DEV,True,1,expose=True)
    files = {"freeze":c.frozen(dev=True)}
    image = sha(public["manifest.json"])
    job = sha(c._job(True,1,image))
    files["input"] = c._input(True,1,sha(hidden["manifest.json"]),image,job,sha(DEV),sha(files["freeze"]),None)
    del hidden,public
    lines = {}
    for key,t in truth.items():
        m = t["m"]
        args = t["y"][8-m:9+m],t["z"][8-m:9+m],t["eps"]
        lines[key] = encode(dict(input_sha256=sha(packed(*args)),v=p.predict(*args)))
        if len(lines)%108==0:
            print("E021 dev generated",len(lines),flush=True)
    files["prediction"] = encode(dict(schema="E021.prediction.1",job_sha256=job,dev=True,groups=1,
                             image_sha256=image,predictions={k:sha(b) for k,b in lines.items()}))
    def original(*unused):
        return ((k,obj(lines[k]),t) for k,t in truth.items())
    def capture(path,data):
        files[path.name] = data
    with patch.object(s,"verified_rows",original),patch.object(s,"put",capture),redirect_stdout(StringIO()):
        s.score(Path("memory"),sha(files["input"]),sha(files["prediction"]),True)
    files["trials.csv"] = files["groups.csv"]
    stream = BytesIO()
    content = b"".join(lines.values())
    with ZipFile(stream,"w",compression=ZIP_DEFLATED) as z:
        z.writestr(MEMBER,content)
    lock = dict(asset="proofs21.zip",zip_sha256=sha(stream.getvalue()),bytes=len(stream.getvalue()),
                jsonl_bytes=len(content),jsonl_sha256=sha(content))
    out = _audit(files,stream,lock,dev=True,groups=1)
    _require(all(files[k]==v for k,v in out.items()), "development reconstruction")
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("accepted damaged evidence")
    for k,v in (("asset","other.zip"),("jsonl_bytes",len(content)+1),
                ("zip_sha256","0"*64),("jsonl_sha256","0"*64)):
        reject(lambda:list(_lines(stream,dict(lock,**{k:v}),432)))
    for n in (431,433):
        reject(lambda:list(_lines(stream,lock,n)))
    bad = obj(files["prediction"])
    bad["predictions"].pop("00001")
    reject(lambda:_bindings(dict(files,prediction=encode(bad)),True,1))
    invalid = {**obj(files["input"]),"private":"0"*64}
    reject(lambda:_regenerate(DEV,invalid,encode(invalid)))
    first = next(k for k,v in lines.items() if obj(v)["v"]["dual"]["cuts"])
    t = truth[first]
    m = t["m"]
    payload = packed(t["y"][8-m:9+m],t["z"][8-m:9+m],t["eps"])
    r = obj(lines[first])
    cut = r["v"]["dual"]["cuts"][0]
    cut["column"] = [0]*len(cut["column"])
    reject(lambda:p.recheck(encode(r),payload))
    r = obj(lines[first])
    r["v"]["a_pair"] = [-.5,.5] if r["v"]["a_pair"]!=[-.5,.5] else [0.,0.]
    reject(lambda:p.recheck(encode(r),payload))
    print("E021 dev recovered",len(lines),"windows",len(content),"bytes",
          "ledger",sha(files["prediction"]),"receipt",sha(out["receipt.json"]),
          "elapsed_s",round(perf_counter()-started,2),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["dev-test"]:
        _dev_test()
    elif len(sys.argv)==4 and sys.argv[1]=="published":
        _published(Path(sys.argv[3]),sys.argv[2])
    else:
        raise SystemExit("Use nameplate()/replay(cfg, target) or python -I -B archive21.py dev-test")
