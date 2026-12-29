"""Selected components, local reference strata and shared supports. No i.i.d. standard errors."""
from fractions import Fraction as Fr
from tables import PAIRS, require, close, dump, review, index, fmean
from effects import root, average

KEY = ("pair","first_row","xmin")


def neighborhoods(b):
    data = index([r for r in review("R253/strata") if r["field"]=="scan_mm"],("pair","group"))
    ids = ("missing","1","2","3","4")
    methods = ("raw","IP","AS","AL","IL","BL")
    rows = []
    for p in PAIRS:
        for i,k in enumerate(ids):
            u = data[p,k]
            v = {m:b.row(54,p,m,"f"+str(i)) for m in methods}
            require(all(x["n"]==u["fine"] for x in v.values()),p,k)
            a = {m:float(v[m]["mae"])*1000 for m in methods}
            for t,m in (("PC","IP"),("raw","raw")):
                close(a[m],float(u[t+"_mae_mm"]),p,k)
            out = dict(pair=p,scan=k,all_n=int(u["n"]),n=int(u["fine"]))
            out.update(a)
            out.update(raw_to_IP=a["raw"]-a["IP"],IP_to_AS=a["IP"]-a["AS"],
                       AS_to_AL=a["AS"]-a["AL"],IP_to_AL=a["IP"]-a["AL"],IL_to_AL=a["IL"]-a["AL"])
            rows.append(out)
        for m in methods:
            x = b.row(54,p,m,"fine")
            z = [v for v in rows if v["pair"]==p]
            require(sum(t["n"] for t in z)==int(x["n"]),p)
            close(average([t[m] for t in z],[t["n"] for t in z]),1000*float(x["mae"]),p,m)
    for k in ids:
        z = [r for r in rows if r["pair"] in PAIRS and r["scan"]==k]
        for macro in (False,True):
            out = dict(pair="macro" if macro else "pooled",scan=k,
                       all_n=sum(r["all_n"] for r in z),n=sum(r["n"] for r in z))
            w = [1 if macro else t["n"] for t in z]
            out.update({field:average([t[field] for t in z],w) for field in z[0] if field not in out})
            if not macro:
                close(out["IP"],float(data["pooled",k]["PC_mae_mm"]),k)
            rows.append(out)
    return rows


def border(b):
    out = []
    for e,a,c in ((49,"sgbm/read/zero","sgbm/read/G"),(53,"G","N"),(53,"G","C"),
                  (53,"G","B48"),(53,"G","B96"),(54,"IP","AS"),(54,"AS","AL"),(55,"G","N")):
        for l in ("all","jump","unknown","smooth"):
            z = [(b.row(e,p,a,l),b.row(e,p,c,l)) for p in PAIRS]
            n = [int(x["n"]) for x,y in z]
            require(all(x["n"]==y["n"] for x,y in z),e,a,c,l)
            active = ("selected" if e==53 else "changed" if e==55 else None)
            diffs = [1000*(float(x["mae"])-float(y["mae"])) for x,y in z if int(x["n"])]
            out.append(dict(exp=e,base=a,new=c,layer=l,n=sum(n),
                            active=sum(int(y[active]) for x,y in z) if active else None,
                            le1m_net=sum(int(x["gross"])-int(y["gross"]) for x,y in z),
                            gain_mm=average(diffs,[v for v in n if v])))
        total,*pieces = out[-4:]
        for name in ("n","le1m_net","active"):
            if total[name] is not None:
                require(total[name]==sum(t[name] for t in pieces),e,a,c,name)
        close(total["gain_mm"],average([t["gain_mm"] for t in pieces],[t["n"] for t in pieces]))
    return out


def blocks(b):
    info = index(review("R261/blocks"),KEY)
    photo = index([r for r in review("R261/removal") if r["method"]=="replay"],KEY)
    flat = index(review("R261/flat"),KEY)
    planes = index(review("R261/planes"),KEY+("source",))
    sample = index(review("R267/scores"),("block","method"))
    require(info.keys()==photo.keys()==flat.keys() and len(info)==5,"block keys")
    details = []
    for j,(k,u) in enumerate(info.items(),1):
        x,y = photo[k],flat[k]
        p,first,left = k
        layer = f"blob_{first}_{left}"
        orig,t,z = [b.row(56,p,m,layer) for m in ("old","T","X")]
        require(u["n"]==x["n"]==y["n"]==orig["n"],k)
        require(x["le1m"]==u["rescued"]==orig["meter"] and x["le1px"]==orig["one"],k)
        full,scored = [planes[k+(a,)] for a in ("outer_q","outer_scored")]
        require(int(u["n"])-int(u["inner"])==int(full["n"])==int(scored["n"]),k)
        require(full["rank"]=="3" and (scored["rank"]=="3" or
                (scored["support"]=="0" and scored["rank"]=="0" and scored["mae_m"]=="")),k)
        n = int(x["n"])
        a,c = [sample[str(j),m] for m in ("p","flat")]
        require(0<int(a["n"])==int(c["n"])<=n,j)
        if j==4:
            require(n==int(a["n"]) and p=="B_270",k)
            for v,w in ((a,x),(c,y)):
                close(float(v["mae_m"]),float(w["mae_m"]),j)
                require(v["le1px"]==w["le1px"] and int(v["gt1m"])+int(w["le1m"])==n,j)
        details.append(dict(block=j,pair=p,first=first,xmin=left,n=n,
                            gain_m=float(x["mae_m"])-float(y["mae_m"]),
                            le1m_net=int(y["le1m"])-int(x["le1m"]),
                            le1px_net=int(y["le1px"])-int(x["le1px"]),
                            sub_n=int(a["n"]),sub_gain_m=float(a["mae_m"])-float(c["mae_m"]),
                            sub_le1px_net=int(c["le1px"])-int(a["le1px"]),
                            interior=int(full["n"]),outer_Q=int(full["support"]),
                            outer_scored=int(scored["support"]),
                            outer_scored_hits=int(scored["le1px"]) if scored["rank"]=="3" else None,
                            T_net_1px=int(t["one"])-int(orig["one"]),
                            T_net_1m=int(t["meter"])-int(orig["meter"]),
                            T_vs_X_1px=int(t["one"])-int(z["one"]),
                            T_vs_X_1m=int(t["meter"])-int(z["meter"])))
    rows = []
    for j in range(6):
        z = [x for x in details if x["block"]!=j]
        total = lambda k:sum(t[k] for t in z)
        weighted = lambda k,w:average([t[k] for t in z],[t[w] for t in z])
        rows.append(dict(remove=j or "none",n=total("n"),pooled_m=weighted("gain_m","n"),
                         macro_m=fmean(t["gain_m"] for t in z),le1m=total("le1m_net"),
                         le1px=total("le1px_net"),pooled_pp=100*total("le1px_net")/total("n"),
                         macro_pp=100*fmean(t["le1px_net"]/t["n"] for t in z),
                         sub_n=total("sub_n"),sub_pooled_m=weighted("sub_gain_m","sub_n"),
                         sub_le1px=total("sub_le1px_net"),share=total("n")/sum(v["n"] for v in details),
                         removed_tie=root(details[j-1]["gain_m"],weighted("gain_m","n")) if j else None,
                         T_net_1px=total("T_net_1px"),T_net_1m=total("T_net_1m")))
    return details,rows


def unseen(b):
    """Bound the positive weight on missing local references. No imputation."""
    info = review("R261/blocks")[3]
    n = int(info["n"])
    require(info["pair"]=="B_270" and n==1407,"target count")
    high = [t for t in review("R267/groups") if t["group"]=="d32" and int(t["lower_or_id"])>=256]
    region = index(review("R267/spatial"),("region",))
    s = index(review("R267/shared"),("key",))
    require({r["lower_or_id"] for r in high}=={"256","288"},"bins")
    for r in high:
        for distinct,links in (("distinct","links"),("unique_q","links_q"),("unique_gross","links_gross")):
            require(int(r[links])==n*int(r[distinct]),distinct)
        require(r["unique_q"]==r["unique_gross"] and r["mass"]==r["positive"]==r["l1"],r)
    size = sum(int(r["distinct"]) for r in high)
    known = sum(int(r["unique_q"]) for r in high)
    require(size==int(region["all",]["n"]) and known==int(region["q",]["n"])
            and size-known==int(region["inside_no_q",]["n"]),"q count")
    stat = lambda key,col="mean": Fr(s[key,][col])
    for col,key in (("bias","bias"),("mass","mass"),("unknown","unknown_bias")):
        close(sum(float(t[col]) for t in high),float(stat(key)),col)
    close(sum(float(t[k]) for t in high for k in ("own","structure")),float(stat("known_bias")))
    close(float(stat("known_bias")+stat("unknown_bias")),float(stat("bias")))
    # Expand the published endpoints by 0.001 px and the reported means/extrema by 1e-8.
    dp,du = Fr(1,1000),Fr(1,10**8)
    low = Fr(region["q",]["dmin"])-Fr(info["dmax_px"])-2*dp
    top = Fr(region["q",]["dmax"])-Fr(info["dmin_px"])+2*dp
    h,c = stat("mass"),stat("known_bias")
    require(low>0 and h>du and c>du and stat("mass","low")>du,"positive differences")
    m1,m2 = (c-du)/top,(c+du)/low
    fb = Fr(b.cover["B_270","sgbm"]["fb"])
    for p in PAIRS:
        close(float(fb),float(b.cover[p,"sgbm"]["fb"]))
    depth_gap = Fr(info["zmin_m"])-Fr(1,10**6)-(fb+Fr(1,10**6))/(Fr(region["inside_no_q",]["dmin"])-dp)
    row = dict(targets=n,anchors=size,links=size*n,known=known,unseen=size-known,
               gross_share_lo=known/size,gross_share_hi=1,extra_to_majority=size//2+1-known,
               mass_high=float(h),d_lower=float(low),d_upper=float(top),
               mass_known_lo=float(m1),mass_known_hi=float(m2),
               mass_unseen_lo=float(h-du-m2),mass_unseen_hi=float(h+du-m1),
               unseen_high_ratio_lo=float(1-m2/(h-du)),unseen_high_ratio_hi=float(1-m1/(h+du)),
               per_target_ratio_lo=float(1-(stat("known_bias","high")+du)/low/(stat("mass","low")-du)),
               depth_gap_lo_m=float(depth_gap),structure_if_own_le1m_lo_m=float(depth_gap-1))
    return [row]


def correlation():
    data = review("R253/spatial")
    index(data,("pair","axis","lag_px"))
    rows = []
    for axis in ("x","y"):
        for t in (1,2,4,8,16):
            d = [r for r in data if r["axis"]==axis and int(r["lag_px"])==t]
            require({r["pair"] for r in d}==set(PAIRS),axis,t)
            vals = [float(r["rho_z"]) for r in d]
            rows.append(dict(axis=axis,lag=t,edges=sum(int(r["edges"]) for r in d),
                             min_rho=min(vals),max_rho=max(vals)))
    return rows


def run(b):
    details,leave = blocks(b)
    return {"blocks.csv":dump(details),"leave.csv":dump(leave),"anchors.csv":dump(unseen(b)),
            "neighbors.csv":dump(neighborhoods(b)),"borders.csv":dump(border(b)),
            "correlation.csv":dump(correlation())}
