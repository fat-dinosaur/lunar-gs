"""No-camera public checks, synthetic failure modes and the 24 comparison decisions."""
import json
from statistics import mean

from support import (HERE, JOBS, KS, NEW, PIDS, PUB, S, boxes, check, corners, height_sets,
                     np, reachable, shifts, trials)
from readings import lookup, SCALE, verify_files
from reachable import candidates
from audit import guard, stats, metadata, check_mask


def examples():
    # Integer hits on either axis, exact last pixel, and the next float above an integer.
    box=(9,12,27,31)
    x=np.array([28.,28.,28.25,28.25,30.,np.nextafter(28.,29.)])
    y=np.array([10.,10.25,10.,10.25,11.,10.])
    pairs=corners(x,y,box)
    size=[len({(row[j],col[j]) for row,col in pairs}) for j in range(len(x))]
    check(size==[1,2,2,4,1,2],"positive weights")
    line=np.arange(12).reshape(3,4)
    check(np.allclose(lookup(line,box,x,y)/SCALE,4*(y-9)+(x-27),rtol=0,atol=1e-13),"bilinear")
    a=np.zeros_like(line,bool)
    a[0,3]=True
    check(guard(a)[1,2] and not guard(a)[1,0] and guard(a).sum()==4,"one pixel, no wrap")
    check(np.array_equal(64*NEW[[0,63,64,4095]],[[-63,-63],[63,-63],[-63,-61],[63,63]]),"centres")
    # 129 eligible points. Odd-cardinality half-cycle is directional.
    mask=np.zeros(4096,bool)
    for oy in (0,32):
        for ox in (0,32):
            mask[oy*64+ox:oy*64+ox+32]=True
    mask[64]=True
    check(check_mask(mask,metadata(mask),"odd"),"fixture")
    rank=sorted(S[mask],key=lambda j:(j%64,j//64))
    x=np.zeros(4096)
    y=x.copy()
    x[rank[0]]=y[rank[64]]=1.
    m,wrong=stats(x,y,mask)
    check(abs(m[3]/np.sqrt(m[0]*m[1])-1)<1e-12 and
          abs(wrong-129/128)<1e-12 and stats(x,y,~np.ones(4096,bool))[0] is None,"odd sign")
    # Nearest even with both signs and explicit reachability including the 7-grid centre.
    check(np.array_equal(np.rint([-.5,.5,-1.5,1.5]),[0,0,-2,2]),"tie rule")
    for k in KS:
        grid,base=height_sets(k)
        can=reachable(k)
        for j in (0,24,52,84):
            explicit=np.zeros(len(grid),bool)
            for tick in np.unique(shifts()[:,j]):
                explicit[base+tick-grid[0]]=True
            check(np.array_equal(can[:,j],explicit),"progression")
        check(not can[grid%4!=0,24].any(),"no eighths at 7-centre")


def decisions():
    doc=json.loads((PUB/"records/E038/summary.json").read_bytes())
    tab=trials(38)
    check(len(tab)==360 and doc["products"]==list(PIDS),"tables")
    for width in (64,128):
        for tag in ("clean","guard","all"):
            group=doc[f"w{width}"][tag]
            rows={m:{int(r["k"]):r for r in tab if int(r["width_m"])==width
                     and r["method"]==m and r["mask"]==tag} for m in "FTGP"}
            check(all(sorted(g)==list(KS) for g in rows.values()),"group")
            for key in ("high","survive","signed"):
                for m,items in rows.items():
                    check(sum(int(t[key]) for t in items.values())==group["methods"][m][key],key)
            for key in ("TF","GT","PT","GP"):
                r=group["pairs"][key]
                for method in ("identity","east","north"):
                    x,y=(rows[q] for q in key)
                    delta=[float(x[j][method])-float(y[j][method]) for j in KS]
                    common=[v for v,j in zip(delta,KS) if int(x[j][method+"_ok"])*int(y[j][method+"_ok"])]
                    a=r[method]
                    check(a["n"]==15 and a["common"]==len(common) and
                          abs(mean(delta)-a["all"])<1.e-9 and sum(v>0 for v in delta)==a["up"] and
                          sum(v<0 for v in delta)==a["down"] and
                          (abs(mean(common)-a["both"])<1.e-9 if common else a["both"]=="NA"),
                          "pair",width,tag,key,method)
                s=r["identity"]
                check(bool(s["common"] and s["both"]>0 and s["up"]>=9 and
                           s["all"]>max(0,r["east"]["all"],r["north"]["all"]))==r["carry"],"carry")


def summary():
    rep=json.loads((HERE/"audit.json").read_bytes())
    check({str(k):v for k,v in verify_files().items()}==rep["published"],"input stamps")
    rows=rep["panels"]
    cross=json.loads((HERE/"cross.json").read_bytes())["results"]
    actual=json.loads((HERE/"reachable.json").read_bytes())
    for c,p in zip(cross,actual,strict=True):
        check((p["k"],p["w"],p["n"],p["common"],p["all_hit"],p["clear"])==
              (c["k"],c["width"],c["n"],c["common"],c["all_hit"],c["clear_per_candidate"]),
              "reachable count check")
        for ex,proof in zip(c["examples"],p["examples"],strict=True):
            check(next(candidates(c["k"],ex),None)==proof and min(ex["weights"])>0,
                  "coefficient witness")
    check([(r["k"],r["w"]) for r in rows]==JOBS,"denominator")
    for a,c in zip(rows,cross,strict=True):
        b=a["diagnostics"]
        check((a["k"],a["w"],b["clean"],b["cross_width"])==
              (c["k"],c["width"],c["n"],c["common"]),"replication")
        check(all(0<=c["common"]<=z<=c["n"]-c["all_hit"] for z in c["clear_per_candidate"]),
              "witness counts")
        check(a["integer_new"]==0 and all(v["integer_hits"]==v["overlap"]==0 for v in a["cameras"]),
              "strict")
    print("rectangle positions",sum(v["size"] for k in KS for v in boxes(k)))
    print("full projections, reachable",sum(a["fine"]*170 for a in rows),
          sum(a["reachable_anchor_ticks"]*2 for a in rows))
    print("unique within each rectangle/width, dictionary subset",
          sum(sum(v["sizes"]) for a in rows for v in a["cameras"]),
          sum(v["reachable"] for a in rows for v in a["cameras"]))
    print("totals", {key:sum(r[key] for r in rows) for key in ("moments","empty","scorable","old_tested")})
    print("max", {key:max(r[key] for r in rows) for key in
                   ("error_old","error_corr","error_moment","error_csv","error_rms","wrong_sign_change")})
    for w in (128,64):
        a=[r for r in rows if r["w"]==w]
        c=[r for r in cross if r["width"]==w]
        print(w,{key:sum(t["diagnostics"][key] for t in a) for key in a[0]["diagnostics"]})
        print("minimum training gap",np.min([t["gaps"] for t in a],axis=0),
              "all eight intersect",sum(t["all_hit"] for t in c),
              "any intersect by camera",np.sum([t["tracks"] for t in c],axis=0),
              "clean per candidate across widths",np.sum([t["clear_per_candidate"] for t in c],axis=0))
        for t in a:
            for name,values in t["groups"].items():
                if len(set(values))>1:
                    print("mask variation",t["k"],w,name,t["extras"],values)


if __name__=="__main__":
    examples()
    decisions()
    summary()
    print("PASS (synthetic checks and public records only)")
