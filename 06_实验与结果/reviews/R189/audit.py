"""R189 independent recomputation. No data under any other observation job."""
from argparse import ArgumentParser
from math import sqrt
import json
from scipy.ndimage import maximum_filter

from support import (HERE, JOBS, NEW, PIDS, PRIORITY, S, boxes, cameras, check,
                     clearance, corners, np, panel, sha256, span, stem, train, trials)
from readings import (KEYS, frozen, history, original, rectangle, sample, surfaces, verify_files)

NAMES=("identity","east","north")
TAGS=("all","clean","guard")


def guard(mask):
    return maximum_filter(mask,size=3,mode="constant",cval=False)


def allowed(mask,foot):
    return ~np.logical_or.reduce([mask[ij] for ij in foot])


def collect(k,w,cams,t,raw,dense,masks,winners):
    # One row per surface, including the extra controls if defined.
    data=[]
    pixels=[]
    spans=[]
    ok={key:np.ones((len(dense),4096),bool) for key in
        ("clean","guard","reachable","selected","other","a_only","b_only")}
    _,other=history(k,192-w)
    ints=0
    for i,cam in enumerate(cams):
        u,v,z=sample(cam,raw[i],k,w,i,t,NEW,dense)
        data.append(z)
        spans.append(span(v))
        ids=corners(u,v,boxes(k)[i]["bounds"])
        ints+=int(np.sum((np.floor(u)==u)|(np.floor(v)==v)))
        a,b,r=masks[i]
        full=a|b
        for key,m in (("clean",full),("guard",guard(full)),("reachable",r),
                      ("selected",winners[i]),("other",other[i][0]|other[i][1]),
                      ("a_only",a),("b_only",b)):
            ok[key]&=allowed(m,ids)
        addresses=np.zeros_like(full)
        for ij in ids:
            addresses[ij]=True
        pixels.append(dict(union=int(addresses.sum()),
                           visited=int(np.count_nonzero(addresses&full)),
                           hash=sha256(np.packbits(addresses,bitorder="little")).hexdigest()))
    ok["all"]=np.ones_like(ok["clean"])
    # Keys from surfaces() interleave controls. Never assume the first eight are the winners.
    check(np.all(~ok["guard"]|ok["clean"]) and np.all(~ok["clean"]|ok["reachable"])
          and np.all(~ok["reachable"]|ok["selected"]),"nested supports")
    return dict(zip(dense,zip(*data))),{s:dict(zip(dense,o)) for s,o in ok.items()},spans,pixels,ints


def main_mask(flags):
    return np.logical_and.reduce([flags[key] for key in KEYS])


def metadata(mask):
    idx=S[mask]
    quad=np.bincount((idx//32)%2+2*(idx//2048),minlength=4).tolist()
    value=0
    for i in idx:
        value |= 1<<int(i)
    return dict(n=len(idx),quadrants=quad,bits=value.to_bytes(512,"little").hex(),
                digest=sha256(idx.astype("<i4").tobytes()).hexdigest())


def check_mask(mask,reference,where):
    got=metadata(mask)
    if got!=reference:
        changed=np.flatnonzero(mask!=np.unpackbits(np.frombuffer(
            bytes.fromhex(reference["bits"]),np.uint8),bitorder="little"))
        raise ValueError(("mask",where,got["n"],reference["n"],changed[:10]))
    return got["n"]>=128 and min(got["quadrants"])>=16


def stats(a,b,mask):
    ix=S[mask]
    n=len(ix)
    if not n:
        return None,0.
    # North-primary is already the raster sequence. East-primary is its transpose.
    e=np.argsort((ix%64)*64+ix//64)
    u=a[ix]-np.mean(a[ix])
    v=b[ix]-np.mean(b[ix])
    j=np.arange(n)
    positive=(j+n//2)%n
    negative=(j-n//2)%n
    out=np.array([u@u,v@v,u@v,u[e]@v[e[positive]],u@v[positive]])/n
    error=0.
    if n%2 and min(out[0],out[1])>0:
        reverse=np.array([u[e]@v[e[negative]],u@v[negative]])/n
        error=float(max(abs(out[-2:]-reverse))/sqrt(out[0]*out[1]))
    return out,error


def evaluate(data,mask,stored,eligible,log):
    measured,inverse=stats(*data,mask)
    log["moments"]+=1
    if measured is None:
        check(stored is None,"empty moment array")
        log["empty"]+=1
        return [None]*3,None
    check(stored is not None and len(stored)==5,"moments missing")
    log["error_moment"]=max(log["error_moment"],float(max(abs(measured-stored))))
    log["wrong_sign_change"]=max(log["wrong_sign_change"],inverse)
    rms=sqrt(min(measured[:2]))
    expected=sqrt(min(stored[:2]))
    check(log["error_moment"]<1e-9 and (rms>=.003)==(expected>=.003), "variance/texture")
    log["error_rms"]=max(log["error_rms"],abs(expected-rms))
    if not eligible or rms<.003:
        return [None]*3,rms
    log["scorable"]+=1
    vals=np.clip(measured[2:]/sqrt(measured[0]*measured[1]),-1.,1.)
    old=np.array(stored[2:])/sqrt(stored[0]*stored[1])
    log["error_corr"]=max(log["error_corr"],float(max(abs(vals-old))))
    check(log["error_corr"]<1e-9,"correlation")
    return vals.tolist(),rms


def check_row(k,w,t,m,tag,ref,mask,eligible,old,score,extra,log):
    values=dict(k=k,width_m=w,method=m,mask=tag,tau=t,n=int(mask.sum()),
                min_quadrant=min(metadata(mask)["quadrants"]),eligible=int(eligible),old_witness=old)
    for side in "ab":
        key=m+side
        x,rms=score[key]
        d=int(frozen()[k,w,m][side+"_d"])
        n,*v=extra.get(key,[None]*4)
        check(bool(d)==(n is not None),"amplitude")
        sub=dict(zip(NAMES,x))
        sub.update(rms=rms,amplitude=d,support=n,orig=v[0],flat=v[1],flip=v[2],
                   beats=int(None not in v and v[0]>max(v[1:])))
        values.update({side+"_"+k:v for k,v in sub.items()})
    for label in NAMES:
        pair=[values[z+"_"+label] for z in "ab"]
        values[label+"_ok"]=int(None not in pair)
        values[label]=min(pair) if None not in pair else -1.
    values["high"]=int(values["identity"]>=.96)
    values["survive"]=old*values["high"]
    values["signed"]=int(values["survive"] and values["a_amplitude"]*values["b_amplitude"]>0
                         and values["a_beats"] and values["b_beats"])
    check(values.keys()==ref.keys(),"trial schema")
    for key,v in values.items():
        expected=ref[key]
        if isinstance(v,float):
            check(expected!="NA" and abs(float(expected)-v)<1e-9,"trial",k,w,m,tag,key,v,expected)
            log["error_csv"]=max(log["error_csv"],abs(float(expected)-v))
        else:
            check(("NA" if v is None else str(v))==expected,"decision",k,w,m,tag,key,v,expected)
    return values


def one(k,w,cams,bands,refs):
    name=stem(k,w)
    past,masks=history(k,w)
    check(past["fold"]==bands[name],"training inputs")
    t=past["fold"]["t"]
    old,dense=surfaces(k,w,t)
    raw=[rectangle(i,k) for i in range(2)]
    wins,witness,n,err=original(k,w,t,cams,raw,old,masks)
    signals,flags,spans,pixels,nhit=collect(k,w,cams,t,raw,dense,masks,wins)
    gaps=clearance(bands,k,w,spans)
    doc=panel(38,k,w)
    check((doc["k"],doc["width"],doc["tau"])==(k,w,t) and doc["old_error"]<1e-9,"panel ID")
    check(doc["lines"]==spans and gaps==doc["spacing"],"dense rows",name,gaps,spans)
    common={key:main_mask(group) for key,group in flags.items()}
    clean=common["clean"]
    main=flags["clean"]
    diagnostics={key:int(a.sum()) for key,a in common.items()}
    diagnostics.update(cross_width=int((clean&common["other"]).sum()),
                       any_single=int(np.logical_or.reduce([main[key] for key in KEYS]).sum()),
                       all_controls=int(np.logical_and.reduce(list(main.values())).sum()))
    log=dict(moments=0,scorable=0,empty=0,error_moment=0.,error_corr=0.,error_rms=0.,
             error_csv=0.,wrong_sign_change=0.)
    rows=[]
    tag_masks={}
    extras=[key for key in KEYS if key+"0" in dense]
    check([r["tag"] for r in doc["groups"]]==list(TAGS),"mask types")
    for group in doc["groups"]:
        tag=group["tag"]
        mask=common[tag]
        enough=check_mask(mask,group["mask"],(name,tag))
        check(set(group["moments"])==set(KEYS) and set(group["extra"])==set(extras),"control set")
        score={key:evaluate(signals[key],mask,group["moments"][key],enough,log) for key in KEYS}
        extra={}
        for key in extras:
            trio=[key,key+"0",key+"-"]
            rec=group["extra"][key]
            part=mask & flags[tag][trio[1]] & flags[tag][trio[2]]
            ok=check_mask(part,rec["mask"],(name,tag,key))
            extra[key]=[int(part.sum())]+[evaluate(signals[z],part,item,ok,log)[0][0]
                                          for z,item in zip(trio,rec["moments"],strict=True)]
        tag_masks[tag]=[int(mask.sum()),*[extra[key][0] for key in extras]]
        for m in "FTGP":
            rows.append(check_row(k,w,t,m,tag,refs[k,w,m,tag],mask,enough,witness[m],score,extra,log))
    out=dict(**past,old_tested=n,error_old=err,lines=spans,gaps=gaps,integer_new=nhit,
             dense_pixels=pixels,groups=tag_masks,extras=extras,diagnostics=diagnostics,**log)
    return rows,out


def run():
    digests=verify_files()
    cams=cameras()
    bands=train(cams)
    refs={(int(r["k"]),int(r["width_m"]),r["method"],r["mask"]):r for r in trials(38)}
    check(len(refs)==360,"denominator")
    rows,results=[],[]
    for k,w in JOBS:
        r,out=one(k,w,cams,bands,refs)
        rows.extend(r)
        results.append(out)
        print(stem(k,w),out["groups"]["clean"],out["groups"]["guard"],
              "gap",out["gaps"],"max CSV",out["error_csv"],flush=True)
    check(len(rows)==360,"full rows")
    return dict(published=digests,panels=results)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    content=run()
    raw=(json.dumps(content,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()
    path=HERE/"audit.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"on-disk report changed")
    print("PASS",sha256(raw).hexdigest())
