"""E021 isolated public dispatcher. The solver receives one binary window per pipe message."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(CODE))

from common21 import (METHODS, THREADS, check, encode, environment, isolated, joint, obj, packed, pin,
                      plain, population, put, read, require, sha, tree)

if __name__ == "__main__":
    isolated()

import numpy as np
import psf_affine_cone as cone
import psf_affine_dual as dual
from psf_affine_dual.proof import verify as proof_verify

PACKAGES = {
    "psf_affine_worlds": ("__init__", "public"), "psf_batch": ("__init__", "public"),
    "psf_affine_cone": ("__init__", "_kernel"), "psf_affine_dual": ("__init__", "proof"),
    "psf_displacement": ("__init__", "proof"),
}
FILES = ("common21.py", "predict21.py", *(f"{name}/{mod}.py" for name, mods in PACKAGES.items()
                                         for mod in mods))
COMMAND = [sys.executable, "-I", "-B", str(CODE/"predict21.py"), "_window"]


def source(root):
    code = tree(root/"code")
    require({p.name for p in code.iterdir()}==set(PACKAGES)|{"common21.py","predict21.py"},
            "wrong public modules")
    for package, modules in PACKAGES.items():
        folder = code/package
        plain(folder, folder=True)
        require({p.name for p in folder.iterdir()}=={name+".py" for name in modules}, "extra source")
    return {name:sha(read(code/name)) for name in FILES}


def verify(root, job_pin):
    from psf_affine_worlds import open_inputs
    root = tree(root)
    require({p.name for p in root.iterdir()} <= {"job.json", "code", "images", "output",
                                                "prediction.json", "prediction.json.part"}, "extra work file")
    body = read(root/"job.json", 16384)
    require(sha(body)==pin(job_pin), "job pin")
    job = obj(body)
    require(set(job)=={"schema","image_pin","prediction","dev","groups","environment"}
            and job["environment"]==environment() and job["schema"]=="E021.isolated.1" and job["prediction"]==source(root), "job contract")
    n = population(job["dev"],job["groups"])
    inputs = open_inputs(root/"images",pin(job["image_pin"]),dev=job["dev"],group_count=job["groups"])
    require(len(inputs)==n, "missing requests")
    return job,inputs


def _arrays(payload):
    require(len(payload) in (152,280), "invalid pipe message")
    x = np.frombuffer(payload, dtype="<f8")
    n = len(x)//2
    require(np.isfinite(x).all() and x[-1] in (2**-28,2**-10), "nonfinite window or unknown epsilon")
    return x[:n],x[n:-1],float(x[-1])


def _a(y,z,eps):
    return [list(map(float, pair)) for pair in cone.comparisons(y,z,eps)]


def predict(y,z,eps):
    """No identifiers, counterpart or batch metadata."""
    a = _a(y,z,eps)
    cert = dual.certify(y,z,eps)
    return dict(zip(METHODS[:3], a, strict=True), dual=cert, joint=joint(a[2],cert["interval"]))


def recheck(raw, payload):
    r = check(raw)
    require(r["input_sha256"] == sha(payload), "wrong window fingerprint")
    args = _arrays(payload)
    v = r["v"]
    require(encode([v[k] for k in METHODS[:3]]) == encode(_a(*args)), "changed A intervals")
    b = v["dual"]
    require(proof_verify(*args,b)==tuple(b["interval"]), "unverified B certificate")
    return r


def _offline(event, args):
    if event.startswith(("socket.connect","socket.bind","socket.getaddrinfo","urllib.Request",
                         "os.system","os.exec","os.spawn")):
        raise PermissionError(event)
    if event=="subprocess.Popen" and not (args[0]==sys.executable and
                                         args[1] in (COMMAND,subprocess.list2cmdline(COMMAND))):
        raise PermissionError("unexpected subprocess")


def _no_files(event,args):
    # Applied after loading the libraries, before reading a request. No dataset or output access.
    if event in ("open","os.listdir","os.scandir","os.chdir","subprocess.Popen","os.remove",
                 "os.rename","os.mkdir","os.rmdir","os.link","os.symlink"):
        raise PermissionError("disallowed solver IO: "+event)


def _window():
    from scipy.optimize import linprog  # eager imports before denying file access
    from threadpoolctl import threadpool_info
    require(all(r["num_threads"]==1 for r in threadpool_info()), "non-serial native math")
    require(not any(m.split(".")[0] in ("psf_affine_worlds","psf_pairs","psf_batch")
                    for m in sys.modules), "batch module in solver")
    sys.addaudithook(_no_files)
    while True:
        msg = sys.stdin.buffer.readline(562)
        if not msg:
            return
        require(msg.endswith(b"\n") and len(msg) in (305,561), "invalid pipe frame")
        payload = bytes.fromhex(msg[:-1].decode("ascii"))
        raw = encode(dict(input_sha256=sha(payload), v=predict(*_arrays(payload))))
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        del raw, msg, payload


def _launch():
    # No caller-specific variables, file names, job pin, request key or allocation passed to the solver.
    allow = {"SYSTEMROOT","WINDIR","PATH","TEMP","TMP","SYSTEMDRIVE",*THREADS}
    env = {k:v for k,v in os.environ.items() if k.upper() in allow}
    return subprocess.Popen(COMMAND, executable=sys.executable, cwd=CODE, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, close_fds=True)


def solve(root, job_pin, worker, workers):
    require(type(worker) is type(workers) is int and 0<=worker<workers<=8, "invalid shard")
    job,reader = verify(root,job_pin)
    require(not any((root/name).exists() for name in ("prediction.json","prediction.json.part")),
            "already sealed or sealing")
    out = root/"output"
    out.mkdir(exist_ok=True)
    tree(out)
    keys = list(reader)[worker::workers]
    child = None
    saved = resumed = 0
    try:
        for key in keys:
            path = out/(key+".json")
            payload = packed(*reader[key])
            if path.exists():
                require(not path.with_suffix(".json.part").exists(), "extra partial")
                recheck(read(path,65536),payload)
                resumed += 1
                continue
            if child is None:
                child = _launch()
            child.stdin.write(payload.hex().encode("ascii")+b"\n")
            child.stdin.flush()
            raw = child.stdout.readline(65537)
            require(raw.endswith(b"\n") and len(raw)<=65536,"missing or oversized solver response")
            recheck(raw,payload)
            put(path,raw)
            saved += 1
            if saved%128==0:
                print("saved",worker,saved,flush=True)
        if child is not None:
            child.stdin.close()
            require(child.stdout.read(1)==b"" and child.wait()==0,"unexpected solver output")
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()
            child.stdin.close()
    require(source(root)==job["prediction"] and sha(read(root/"job.json"))==job_pin,"code drift")
    print("worker",worker,"saved",saved,"resumed",resumed,flush=True)


def ledger(root,job_pin,*,proofs=True):
    """Hash-only pass is reserved for rechecking an already verified authoritative seal."""
    job,reader = verify(root,job_pin)
    out = tree(root/"output")
    require({p.name for p in out.iterdir()}=={k+".json" for k in reader},"incomplete output")
    entries,seen = {},{}
    for k in reader:
        payload = packed(*reader[k])
        raw = read(out/(k+".json"),65536)
        if proofs:
            recheck(raw,payload)
        else:
            require(check(raw)["input_sha256"]==sha(payload),"changed observation")
        entries[k] = sha(raw)
        require(seen.setdefault(sha(payload),entries[k])==entries[k],"inconsistent repeated input")
    require(source(root)==job["prediction"] and sha(read(root/"job.json"))==job_pin,"changed job")
    return encode(dict(schema="E021.prediction.1",job_sha256=job_pin,dev=job["dev"],
                       groups=job["groups"],image_sha256=job["image_pin"],predictions=entries))


def main():
    sys.addaudithook(_offline)
    if sys.argv[1:]==["_window"]:
        _window()
        return
    root = CODE.parent
    require(CODE.name=="code", "use the isolated work/code copy")
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("job_pin")
    sub = p.add_subparsers(dest="action",required=True)
    s = sub.add_parser("predict",allow_abbrev=False)
    s.add_argument("worker",type=int)
    s.add_argument("workers",type=int)
    sub.add_parser("seal",allow_abbrev=False)
    args = p.parse_args()
    if args.action=="predict":
        solve(root,args.job_pin,args.worker,args.workers)
    else:
        body = ledger(root,args.job_pin)
        put(root/"prediction.json",body)
        print(sha(body))


if __name__=="__main__":
    main()
