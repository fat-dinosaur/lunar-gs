"""Blind E011 inference. Requires explicit pinned inputs and an independent, fresh package."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from contract11 import (OUTPUT_SIZE, INPUT_SIZE, OUTPUTS, code, EXPERIMENT, checked,
                        sha, inputs, inventory, encode, json_at, pack_output, unpack_output,
                        unpack_input, pack_input, require, resume)


def evidence(h, phase, public, package):
    obj, ids = inputs(public, h, phase)
    out = package/"outputs"
    inventory(out, ids, ".bin")
    rows = {}
    for k in ids:
        checked(public/"inbox"/(k+".bin"), obj["inputs"][k], INPUT_SIZE)
        p = out/(k+".bin")
        require(p.stat().st_size==OUTPUT_SIZE and not p.is_symlink(), "bad file")
        raw = p.read_bytes()
        unpack_output(raw)
        rows[k] = sha(raw)
    return dict(id=EXPERIMENT, phase=phase, code=code(), inputs_sha256=h,
                order=list(OUTPUTS), predictions=rows)


def verify(h, seal, phase, public, package):
    saved = json_at(package/"prediction.json",seal)
    measured = evidence(h, phase, public, package)
    require(encode(measured)==encode(saved), "output evidence")
    return saved["predictions"]


def predict(h, phase, public, package, i, workers):
    obj, ids = inputs(public,h,phase)
    require(0<=i<workers<=8 and not (package/"prediction.json").exists(), "worker")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from guarded_gs import predict as guarded
    for n in range(i,len(ids),workers):
        k = ids[n]
        raw = checked(public/"inbox"/(k+".bin"), obj["inputs"][k], INPUT_SIZE)
        c,z = unpack_input(raw)
        t = perf_counter()
        estimates = guarded(c, z, verified_nonempty=obj["constructed_nonempty"])
        elapsed = perf_counter()-t
        require(pack_input(c,z)==raw, "mutated input")
        resume(package/"outputs"/(k+".bin"),pack_output(estimates))
        print(n+1,len(ids),k,"%.4f"%elapsed,flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("step",choices=("predict","seal"))
    cli.add_argument("input_sha256")
    cli.add_argument("public",type=Path)
    cli.add_argument("package",type=Path)
    cli.add_argument("--worker",nargs=2,type=int,default=(0,1))
    cli.add_argument("--dev",action="store_true")
    a = cli.parse_args()
    phase = "dev" if a.dev else "formal"
    args = (a.input_sha256, phase, a.public, a.package)
    if a.step=="predict":
        predict(*args,*a.worker)
    else:
        blob = encode(evidence(*args))
        print(phase, "prediction root", resume(a.package/"prediction.json",blob))
