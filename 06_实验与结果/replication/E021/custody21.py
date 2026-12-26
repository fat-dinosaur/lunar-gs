"""E021 controller. No seed draw. Formal construction requires a prior complete commitment."""
from argparse import ArgumentParser
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALG, MATH, DATA = (ROOT/name for name in ("05_算法代码","02_高斯泼溅学习","04_月球数据"))
HOME = ROOT/"local/04_训练输出/E021"
sys.path[:0] = list(map(str,(HERE,DATA,MATH,ALG)))

from common21 import (NFORMAL, check, encode, environment, fingerprint, isolated, obj, pin,
                      population, put, read, require, sha, tree)

isolated()

from psf_affine_worlds import generate_batch, reveal, verify_batch
from predict21 import FILES, ledger, source

DEV = bytes(range(32))
BASE = {"psf_affine_worlds":DATA, "psf_batch":DATA, "psf_affine_cone":MATH,
        "psf_affine_dual":ALG, "psf_displacement":ALG}
PREDICTION = {BASE.get(name.partition("/")[0],HERE)/name:name for name in FILES}
EXTRA = (HERE/"custody21.py",DATA/"psf_affine_worlds/custody.py",DATA/"psf_batch/custody.py",
         DATA/"psf_pairs/__init__.py",DATA/"psf_pairs/_truth.py")
FORMAL = (HERE/"score21.py",HERE.parents[1]/"protocols/E021_实施.md")


def frozen(*, dev=False):
    """Development does not stand in for the mandatory formal score and protocol."""
    files = (*PREDICTION,*EXTRA, *(() if dev else FORMAL))
    sources = {}
    for path in files:
        body = read(path)
        require(body.strip(), "empty registered source "+path.name)
        sources[path.relative_to(ROOT).as_posix()] = sha(body)
    return encode(dict(schema="E021.freeze.1", development=dev, sources=sources,
                       environment=environment(), formal_groups=NFORMAL, requests=432*NFORMAL))


def _freeze(freeze_pin):
    lock = frozen()
    require(sha(lock)==pin(freeze_pin) and read(HERE/"freeze.json")==lock,"source registration changed")
    return lock


def _commitment(freeze_pin, seed_sha):
    return encode(dict(schema="E021.commitment.1",freeze=pin(freeze_pin),seed_sha256=pin(seed_sha),
                       groups=NFORMAL,requests=432*NFORMAL))


def _registered(commitment_pin):
    b = read(HERE/"commitment.json",2048)
    require(sha(b)==pin(commitment_pin), "commitment pin")
    c = obj(b)
    require(_commitment(c["freeze"],c["seed_sha256"])==b,"invalid commitment")
    _freeze(c["freeze"])
    return c


def _master():
    seed = read(tree(HOME/"draw")/"seed.bin",32)
    require(len(seed)==32 and seed!=DEV,"expected an independently supplied 32-byte value")
    return seed


def _job(dev, groups, image_pin):
    return encode(dict(schema="E021.isolated.1",dev=dev,groups=groups,image_pin=pin(image_pin),
                       prediction={name:sha(read(path)) for path,name in PREDICTION.items()},
                       environment=environment()))


def _input(dev,groups,private,image,job,seed_sha,freeze,commitment):
    return encode(dict(dev=dev,groups=groups,private=pin(private),image=pin(image),job=pin(job),
                       seed_sha256=pin(seed_sha),freeze=pin(freeze),commitment=commitment))


def setup(folder, master, groups, dev, *, commitment=None):
    population(dev,groups)
    require(type(master) is bytes and len(master)==32 and (master==DEV)==dev, "wrong master mode")
    lock = frozen(dev=dev)
    if dev:
        require(commitment is None, "unexpected development commitment")
    else:
        require(_registered(commitment)["seed_sha256"]==sha(master), "master not committed")
    folder.mkdir(parents=True,exist_ok=False)
    w = tree(folder)/"work"
    w.mkdir()
    cfg = dict(dev=dev,group_count=groups)
    p,i = generate_batch(master,folder/"custody",w/"images",approved=not dev,**cfg)
    for path,name in PREDICTION.items():
        put(w/"code"/name,read(path))
    job = _job(dev,groups,i)
    require(obj(job)["prediction"]==source(w) and frozen(dev=dev)==lock,"source changed during setup")
    put(w/"job.json",job)
    record = _input(dev,groups,p,i,sha(job),sha(master),sha(lock),commitment)
    put(folder/"input.json",record)
    return record


def _bound(folder,input_pin,dev):
    file = read(tree(folder)/"input.json",4096)
    require(sha(file)==pin(input_pin), "input pin")
    a = obj(file)
    population(dev,a["groups"])
    require(a["dev"] is dev and a["freeze"]==sha(frozen(dev=dev)), "input lock or mode")
    require(file==_input(dev,a["groups"],a["private"],a["image"],a["job"],a["seed_sha256"],
                         a["freeze"],a["commitment"]), "input fields")
    if dev:
        require(a["commitment"] is None and a["seed_sha256"]==sha(DEV), "unexpected development seed")
    else:
        c = _registered(a["commitment"])
        require(c["seed_sha256"]==a["seed_sha256"] and file==read(HERE/"input.json"),"published input")
    w = tree(folder/"work")
    job = read(w/"job.json",16384)
    require(sha(job)==a["job"] and job==_job(dev,a["groups"],a["image"]), "different job or code")
    return a


def _sealed(folder,input_pin,seal,dev,*,published,proofs):
    a = _bound(folder,input_pin,dev)
    w = folder/"work"
    body = read(w/"prediction.json")
    require(sha(body)==pin(seal), "prediction pin")
    if published:
        require(body==read(HERE/"prediction.json"), "unpublished seal")
    require(body==ledger(w,a["job"],proofs=proofs), "different prediction")
    cfg = dict(dev=dev,group_count=a["groups"])
    verify_batch(folder/"custody",w/"images",a["private"],a["image"],**cfg)
    master = read(folder/"custody/seed.bin",32)
    require(sha(master)==a["seed_sha256"],"different master")
    return a,body,master


def _disclosure(input_pin,seal,a,master):
    return encode(dict(schema="E021.reveal.1",freeze=a["freeze"],commitment=a["commitment"],
                       input=pin(input_pin),prediction=pin(seal),seed_hex=master.hex()))


def verified_rows(folder,input_pin,seal,dev):
    """Yield (ID, whole prediction record, 17-point truth) in order, after full checks."""
    folder = tree(folder)
    a,body,master = _sealed(folder,input_pin,seal,dev,published=not dev,proofs=True)
    if not dev:
        require(read(HERE/"reveal.json")==_disclosure(input_pin,seal,a,master), "not disclosed")
    truth = reveal(folder/"custody",a["private"],dev=dev,group_count=a["groups"])
    hashes = obj(body)["predictions"]
    require(list(truth)==list(hashes) and len(truth)==population(dev,a["groups"]), "unmatched population")
    out = folder/"work/output"
    # Bind each scored window to the exact observation, including nested short-window slices.
    for key,row in truth.items():
        raw = read(out/(key+".json"),65536)
        require(sha(raw)==hashes[key], "changed record "+key)
        result = check(raw)
        m = row["m"]
        sl = slice(8-m,9+m)
        require(result["input_sha256"]==fingerprint(row["y"][sl],row["z"][sl],row["eps"]),
                "truth binding "+key)
        yield key,result,row


def _announce(body):
    print(encode(dict(input_pin=sha(body),job_pin=obj(body)["job"])).decode(),end="")


def _register(name,body):
    put(HERE/name,body)
    print(name,sha(body),flush=True)


def _replay(reveal_pin,name):
    require(re.fullmatch(r"replay[A-Za-z0-9_]+",name), "replay name")
    raw = read(HERE/"reveal.json",4096)
    require(sha(raw)==pin(reveal_pin), "reveal pin")
    d = obj(raw)
    c = _registered(d["commitment"])
    master = bytes.fromhex(d["seed_hex"])
    orig = read(HERE/"input.json",4096)
    a = obj(orig)
    published = read(HERE/"prediction.json")
    require(raw==_disclosure(sha(orig),sha(published),a,master)
            and sha(master)==c["seed_sha256"]==a["seed_sha256"] and a["freeze"]==c["freeze"]
            and obj(published)["job_sha256"]==a["job"],"invalid disclosed inputs")
    record = setup(HOME/name,master,NFORMAL,False,commitment=d["commitment"])
    require(record==orig,"different regenerated inputs")
    _announce(record)


def main():
    parser = ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest="task",required=True)
    dev = sub.add_parser("dev",allow_abbrev=False)
    dev.add_argument("name")
    dev.add_argument("groups",type=int,choices=range(1,5))
    sub.add_parser("freeze")
    for cmd in ("commit","formal","replay"):
        p = sub.add_parser(cmd,allow_abbrev=False)
        p.add_argument("pin")
        if cmd=="replay":
            p.add_argument("name")
    for cmd in ("publish","reveal"):
        p = sub.add_parser(cmd,allow_abbrev=False)
        p.add_argument("input_pin")
        p.add_argument("seal")
    args = parser.parse_args()
    folder = HOME/"evaluation"
    if args.task=="dev":
        require(re.fullmatch(r"dev[A-Za-z0-9_]+",args.name), "development name")
        _announce(setup(HOME/args.name,DEV,args.groups,True))
    elif args.task=="freeze":
        _register("freeze.json",frozen())
    elif args.task=="commit":
        _freeze(args.pin)
        _register("commitment.json",_commitment(args.pin,sha(_master())))
    elif args.task=="formal":
        _registered(args.pin)
        record = setup(folder,_master(),NFORMAL,False,commitment=args.pin)
        _register("input.json",record)
        _announce(record)
    elif args.task=="publish":
        _,body,_ = _sealed(folder,args.input_pin,args.seal,False,published=False,proofs=True)
        _register("prediction.json",body)
    elif args.task=="reveal":
        a,_,master = _sealed(folder,args.input_pin,args.seal,False,published=True,proofs=False)
        _register("reveal.json",_disclosure(args.input_pin,args.seal,a,master))
    else:
        _replay(args.pin,args.name)


if __name__=="__main__":
    main()
