"""E011 secondary decoder. Verify every commitment before comparing predictions to truth."""
from argparse import ArgumentParser
import csv
from io import StringIO
from math import comb, fsum
from pathlib import Path

from contract11 import (GROUPS,N,OUTPUT_SIZE,checked, code, encode, inputs, np, HERE,
                        require, resume, sha, unpack_input, unpack_output, published)
from predict11 import verify
from generate11 import LEVELS, M, generate

GUARDED = ("loose","single","guard")
METHODS = ("initial","proposal","half",*GUARDED)
CONTROLS = ("up","down","null")


def mean(values):
    return fsum(values)/len(values)


def tab(rows):
    f = StringIO(newline="")
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def verify_worlds(base, input_pin, output_pin, phase, released):
    public, package = base/"public", base/"package"
    manifest, ids = inputs(public, input_pin, phase)
    hashes = verify(input_pin, output_pin, phase, public, package)
    # Do not read the hidden draw until both roots have been verified.
    if phase == "dev":
        master = bytes(range(32))
    elif released:
        master = bytes.fromhex(released.read_text(encoding="ascii"))
    else:
        master = (base/"custody/seed.bin").read_bytes()
    require(sha(master)==manifest["seed_commitment"],"wrong seed")
    worlds = {}
    for g in range(GROUPS if phase=="formal" else 1):
        twins = {}
        for k,raw,name,truth,boxes,r,shifts,square in generate(master,g):
            require(k not in worlds and sha(raw)==manifest["inputs"][k] and
                    (public/"inbox"/(k+".bin")).read_bytes()==raw, "input reconstruction")
            if name in ("up","down"):
                twins[name] = hashes[k]
            worlds[k] = (g,name,raw,truth,boxes,r,shifts,square)
        require(twins["up"]==twins["down"],"same images, unequal predictions")
    require(sorted(worlds)==ids, "lost worlds")
    return worlds, hashes, master


def validate(c, initial, pred, target, boxes, name):
    from certified_patch import scan, shorten, T
    from guarded_gs.inverse import box_bounds
    loose,tight = box_bounds(c)
    for lo,hi in loose,tight:
        require(((lo*M<=boxes)&(boxes<=hi*M)).all(),"clean box excluded")
    require(np.array_equal(pred["half"],(initial+pred["proposal"])*.5),"half step")
    test = dict(slopes=("-1/2","1/2"),shift_m=("1/16","1/16"),cap_m=4,
                slope="1/4",gsd_m=1,linked=True)
    for m in GUARDED:
        low, high = loose if m=="loose" else tight
        scale = (1,) if m=="single" else (1,2,4,8)
        region = scan(low,high,scales=scale,**test)
        require(not region.empty and all(
            any(64*a<=T*int(q)<=64*b for a,b in intervals)
            for line,z in zip(region.rows,target,strict=True)
            for intervals,q in zip(line,z,strict=True)), "truth not in certified union")
        if m=="guard":
            a,b = region.envelope_m()
            require(np.array_equal(a,pred["lower"]) and np.array_equal(b,pred["upper"]), "envelope")
        action = pred[m]
        require(np.array_equal(action,shorten(region,initial,pred["proposal"],verified_nonempty=True)),
                "miscomputed action")
        for end in (target/64., pred["proposal"]):
            require(np.all((action>=np.minimum(initial,end)) & (action<=np.maximum(initial,end))),
                    "unprotected update")
        if name in CONTROLS:
            require(np.array_equal(action, initial), "unchanged control moved")


def performance(z, initial, target, r):
    errors = z-target/64.
    harm = np.abs(errors) - np.abs(initial-target/64.)
    def contrast(d):
        return d[(r>=11)&(r<=13)].mean()-d[r<=3].mean()
    return dict(mae_m=float(abs(errors).mean()),mse_m2=float((errors**2).mean()),
                depth_error_m=float(abs(contrast(errors))),changed=int((z!=initial).sum()),
                harmed=int((harm>0).sum()),max_harm_m=float(max(0.,harm.max())))


def assess(base, worlds, hashes):
    outcomes = []
    for k,(g,name,raw,target,boxes,r,shifts,square) in worlds.items():
        c,z = unpack_input(raw)
        data = checked(base/"package/outputs"/(k+".bin"), hashes[k], OUTPUT_SIZE)
        pred = unpack_output(data)
        validate(c,z,pred,target,boxes,name)
        for m in METHODS:
            metric = performance(z if m=="initial" else pred[m],z,target,r)
            require(m not in GUARDED or metric["harmed"]==0, "unsafe")
            outcomes.append(dict(group=g,scene=name,key=k,shape="square" if square else "euclidean",
                                 d0_128=shifts[0],d1_128=shifts[1],method=m,**metric))
        if (len(outcomes)//len(METHODS))%32==0:
            print(len(outcomes)//len(METHODS), "worlds verified", flush=True)
    return outcomes


def exact_tail(k, n):
    require(type(k) is int and 0<=k<=n, "test count")
    return sum(comb(n,j) for j in range(k,n+1))/2**n


def summarize(outcomes,n):
    by = {(v["group"],v["scene"],v["method"]):v for v in outcomes}
    require(len(by)==len(outcomes)==n*len(LEVELS)*len(METHODS), "incomplete table")
    groups = []
    for g in range(n):
        def measure(m,k="mae_m"):
            return mean([by[g,j,m][k] for j in ("pit","hill")])
        gain = measure("initial")-measure("guard")
        inc = measure("single")-measure("guard")
        motion = measure("guard","changed")/(N*N)
        groups.append(dict(group=g, improvement_m=gain, increment_m=inc, motion=motion,
                           H1=gain>=.025 and motion>=.08,H2=inc>=.005))
    primary = {}
    for h in ("H1","H2"):
        k = sum(x[h] for x in groups)
        p = exact_tail(k,n)
        primary[h] = dict(groups=n,qualified=k,probability=p,bonferroni=min(1.,p*2),
                          reject=(p<=.025) if n==GROUPS else None)
    aggregates = []
    blocks = [(v,(v,)) for v in LEVELS]+[("strong",("pit","hill")),("all",LEVELS)]
    for label,levels in blocks:
        for m in METHODS:
            rows = [x for x in outcomes if x["method"]==m and x["scene"] in levels]
            total = len(rows)*N*N
            aggregate = {k:mean([r[k] for r in rows]) for k in ("mae_m","mse_m2","depth_error_m")}
            aggregates.append(dict(scenes=label,method=m,cells=total,**aggregate,
                                   motion=sum(r["changed"] for r in rows)/total,
                                   harmed=sum(r["harmed"] for r in rows),
                                   max_harm_m=max(r["max_harm_m"] for r in rows)))
    return groups, primary, aggregates


def score(base, h, seal, phase, released=None):
    worlds, hashes, master = verify_worlds(base,h,seal,phase,released)
    outcomes = assess(base,worlds,hashes)
    groups,tests,aggregate = summarize(outcomes,GROUPS if phase=="formal" else 1)
    folder = base/"report"
    files = {}
    for name, rows in (("trials.csv",outcomes),("aggregate.csv",aggregate),("tests.csv",groups)):
        files[name] = resume(folder/name,tab(rows))
    files["seed.hex"] = resume(folder/"seed.hex",(master.hex()+"\n").encode("ascii"))
    summary=dict(id="E011",phase=phase,code=code(),inputs_sha256=h,predictions_sha256=seal,
                 tests=tests,protected_checks="passed",files=files,worlds=len(worlds),
                 groups=len(groups),cells=len(worlds)*N*N,
                 promote=all(t["reject"] for t in tests.values()) if phase=="formal" else None)
    print(phase,"summary",resume(folder/"summary.json",encode(summary)))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("base",type=Path)
    cli.add_argument("input_sha256")
    cli.add_argument("output_sha256")
    cli.add_argument("--dev",action="store_true")
    cli.add_argument("--seed-hex",type=Path)
    cli.add_argument("--revision")
    a=cli.parse_args()
    if not a.dev and not a.seed_hex:
        published(a.revision, (HERE/"commitment.json", HERE/"input.json", HERE/"prediction.json"))
        checked(HERE/"input.json",a.input_sha256)
        checked(HERE/"prediction.json",a.output_sha256)
    score(a.base,a.input_sha256,a.output_sha256,"dev" if a.dev else "formal",a.seed_hex)
