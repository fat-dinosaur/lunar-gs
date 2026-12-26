"""Single-thread CPU. --record creates missing proof tables only. Default replay verifies bytes."""
import json
from pathlib import Path
import sys
from geometry import np,check,X,Y,CENTERS,disk,diff,between,box_disk
import boxes
import branches
import independent
from limits import catalogue,study,split,extremes,solve


def tests(rec,all_stats,panels):
    z = X+Y-32
    # A symmetric nonempty example is necessarily fixed under q=1.
    v,why = branches.infer(rec,z-144,z+144,z,True)
    check((v==0).all() and why=="opposite signs remain","ambiguous")
    v,why = branches.infer(rec,z,z+144,z)
    check((v==0).all() and why=="no authorization","authorization")
    for sign in (-1,1):
        a,b = (z,z+144) if sign==1 else (z-144,z)
        u,info = branches.infer(rec,a,b,z,True)
        check(info["sign"]==sign and info["surviving_parameter_keys"]==225,"sign-only")
        check(u*sign>=0,"movement sign")
    # The uncorrected equality is false: center (14,14), square primary, disk secondary.
    example = 10*np.clip(11-np.maximum(abs(X-14),abs(Y-14)),0,8)
    example += 4*np.maximum(0,6-np.sqrt((X-11)**2+(Y-16)**2).astype(int))
    check(example[16,7]==48 and example[16,25]==0, "satellite counterexample")
    # Exercise all four directed branch actions with t-independent synthetic boxes.
    checks = 0
    for polarity in (-1,1):
        for left,right in [(30,10),(10,30),(20,20)]:
            for p in (-2,-1,1,2):
                a,b = (left*polarity,right*polarity)
                u,cert = branches.two_boxes(rec,(a-9,a+10),(b-10,b+10),p,authorized=True)
                check(cert["sign"]==polarity and cert["meets_quarter"], "coarse rule")
                check(polarity*u>=0,"coarse sign")
                check(polarity*(a-b)*cert["side"]<=0, "coarse half")
                checks += 1
    u,why = branches.two_boxes(rec,(10,30),(10,30),2,authorized=True)
    check((u==0).all() and why=="both halves remain","sharp width")
    # Do not return a putative guarantee on plainly inconsistent or narrowed inputs.
    for call,reason in [
        (lambda: branches.two_boxes(rec,(1,1),(1,1),1,authorized=True),"no feasible probe branch"),
        (lambda: branches.two_boxes({},(10,10),(30,30),1,authorized=True),
         "incomplete or unexpected shape keys"),
        (lambda: branches.infer(rec,z,z,z,True),"no feasible shape branch"),
        (lambda: branches.infer(rec,z+1,z,z,True),"empty box")]:
        try:
            call()
        except ValueError as exc:
            check(str(exc)==reason,"wrong rejection")
        else:
            raise ValueError("missing rejection: "+reason)
    # Recheck all support probes, not just one example.
    for key,(lo,hi) in rec.items():
        for j,(l,h) in zip((535,553,247,841),branches.probe_ranges(*key)):
            check(l<=lo[j]<=hi[j]<=h, "satellite bounds")
    for name in ["x<=16","x>=16","y<=16","y>=16","R=11","R>=12"]:
        for m in panels[name].values():
            check(m["meets_quarter"] and m["moves"]*20>=1089 and
                  m["abs_sum_ticks"]*50>=1089*64 and m["pair_sum_ticks"]*100>=198*64,
                  "structural threshold failure")
    # Maximum supported true reading at (16,14), disk primary + square satellite.
    x,y = 16,14
    w = 12*np.clip(13-np.sqrt((X-x)**2+(Y-y)**2).astype(int),0,11)
    w += 2*np.maximum(6-np.maximum(abs(X-x),abs(Y-y)),0)
    check(disk(w)[10] == 1840*216, "denominator witness")
    # Verify the short upper-bound witnesses, independently of the support table.
    h1 = 10*np.maximum(11-np.maximum(3,np.sqrt((X-18)**2+(Y-18)**2).astype(int)),0)
    h1 += 4*np.maximum(0,4-np.maximum(abs(X-18),abs(Y-18)))
    h2 = 10*np.maximum(13-np.maximum(3,np.maximum(abs(X-14),abs(Y-18))),0)
    h2 += 4*np.maximum(6-np.sqrt((X-11)**2+(Y-15)**2).astype(int),0)
    check(h1[12:17,8]==[0,0,10,10,10],"point upper bound")
    check(diff(h2)[12:17,1]==[4,-2,-12,-22,-22],"star upper bound")
    check(all_stats["joint"]["2"]["min_fraction"]=="99/460","reference optimum")
    return dict(stub_calls=checks,satellite_example_ticks=[48,0],upper_sum_ticks=1840)


def run():
    rec = catalogue()
    stats,_ = study(rec)
    groups = branches.compare(rec)
    brute = independent.full_catalogue()
    check(set(brute)==set(rec) and all(np.array_equal(brute[k],rec[k]) for k in rec),
          "factorization mismatch")
    count = independent.branches(brute,groups)
    short = {}
    for name,low,high in (("sign",14,18),("x<=16",14,16),("x>=16",16,18)):
        group = {k:v for k,v in rec.items() if low<=CENTERS[k[0]][0]<=high}
        short[name] = {}
        for p in (-2,-1,1,2):
            u,info = branches.policy(group,p)
            opt,ratio = independent.maxima({k:brute[k] for k in group},p)
            check((u==opt).all() and info["ratio"]==ratio,"oracle mismatch")
            check(info["min_all25_slack"]>=0,"all candidate centers")
            short[name][str(p)] = u.tolist()
    # Check the independent marginal boxes too, including the 25 mixed means as separate rows.
    lo,hi,_ = extremes(rec)
    a,_,_ = split(lo)
    b,_,_ = split(hi)
    l,h = box_disk(a,b)
    for p in (-2,-1,1,2):
        left = a[:,[4,8,12,20,24,28]]-b[:,[16]]
        right = b[:,[4,8,12,20,24,28]]-a[:,[16]]
        v = solve(a,left,right,p)
        check(between(disk(v),l,h),"marginal all centers")
    report = dict(scope="Integer mathematical examples only. No sensor or trial data.",
                  tick_m="1/64", simplex=boxes.simplex(), slope=boxes.slope_unlock(),
                  brute_boxes=boxes.brute(), all_shapes=stats, independent_branch_checks=count,
                  extra_checks=tests(rec,stats,groups), policies=groups)
    return {"results.json":report,"certificates.json":short}


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--record"]),"usage: verify.py [--record]")
    root = Path(__file__).resolve().parent
    for name,data in run().items():
        text = (json.dumps(data,allow_nan=False,sort_keys=True,indent=2)+"\n" if name=="results.json"
                else json.dumps(data,separators=(",",":"))+"\n").encode()
        path = root/name
        if sys.argv[1:]:
            with path.open("xb") as f:
                f.write(text)
        else:
            check(path.read_bytes()==text,"proof record changed: "+name)
        print(name,len(text),"OK")
