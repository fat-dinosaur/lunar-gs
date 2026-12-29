"""Domains and partial identification by possible disagreement sets."""
from tables import PAIRS, GRID, groups, successes, require, close, dump, fmean, fsum

MEASURES = ("le1m","le20mm","le1px")
SWITCHES = [(53,"G",m) for m in ("N","C",*GRID)]
SWITCHES += [(53,"raw","N0"),(53,"raw","C0"),(53,"B192","B96"),(53,"B96","B48"),(55,"G","N")]


def denom(b):
    rows = []
    for p in PAIRS:
        y,s = b.count(p),b.matched(p)
        q = int(b.cover[p,"sgbm"]["q"])
        require(q==int(b.cover[p,"photo"]["q"]),p)
        peak = sum(t["any_peak"]["T"] for t in b.blocks(56,p))
        sx = sum(t["switched"] for t in b.blocks(55,p))
        sf = int(b.row(55,p,"raw")["switched"])
        require(s<=peak<=y and sf<=sx<=y,p)
        rows.append(dict(pair=p,Q=q,Y=y,F=s,Q_without_F=q-s,Y_without_F=y-s,
                         T_any=peak,T_none=y-peak,N55_all_switch=sx,N55_switch_in_F=sf,
                         N55_switch_out=sx-sf))
    rows.append(dict(pair="pooled",**{k:sum(r[k] for r in rows) for k in rows[0] if k!="pair"}))
    return rows


def pair_switch(b,e,a,c,p):
    """Assumes same estimates off intervention, including outside scored support."""
    x,y = [b.row(e,p,m) for m in (a,c)]
    if e==53:
        all_k = sum(t["counts"][c][0]-t["counts"][a][0] for t in b.blocks(e,p))
        seen = int(y["selected"])-int(x["selected"])
    elif (e,a,c)==(55,"G","N"):
        all_k = sum(t["switched"] for t in b.blocks(e,p))
        seen = int(b.row(e,p,"raw")["switched"])
        for l,t in [("all","flip"),("fine","flip_fine"),("gross","flip_gross")]:
            u,v = [b.row(e,p,m,l) for m in (a,c)]
            f,g = [b.row(e,p,m,t) for m in (a,c)]
            require(int(v["changed"])==int(f["n"])==int(g["n"])==int(g["changed"]),p,l)
            diff = lambda i,j:[s-t for s,t in zip(successes(j),successes(i),strict=True)]
            require(diff(u,v)==diff(f,g),p,l)
            def gap(i,j):
                return (float(i["mae"])-float(j["mae"]))*int(i["n"]) if int(i["n"]) else 0.
            close(gap(u,v),gap(f,g),p,l)
    else:
        raise KeyError(e,a,c)
    n = b.count(p)
    uncertain = all_k-seen
    require(0<=seen<=b.matched(p) and 0<=uncertain<=n-b.matched(p),e,p,a,c)
    net = [v-u for u,v in zip(successes(x),successes(y),strict=True)]
    require(max(map(abs,net))<=seen,p,a,c)
    return n,seen,uncertain,net


def switch_bounds(b):
    result = []
    for e,a,c in SWITCHES:
        stats = {p:pair_switch(b,e,a,c,p) for p in PAIRS}
        for key,ps in groups():
            n,k,m,delta = zip(*(stats[p] for p in ps),strict=True)
            lo,hi = [],[]
            row = dict(exp=e,base=a,new=c,group=key,Y=sum(n),F=sum(b.matched(p) for p in ps),
                       active_F=sum(k),active_unscored=sum(m))
            for j,name in enumerate(MEASURES):
                obs = [v[j] for v in delta]
                d = sum(obs)
                row[name+"_net"] = d
                row[name+"_lo"] = d-sum(m)
                row[name+"_hi"] = d+sum(m)
                if j==0:
                    lo = [(v-u)/t for v,u,t in zip(obs,m,n,strict=True)]
                    hi = [(v+u)/t for v,u,t in zip(obs,m,n,strict=True)]
            row.update(le1m_macro_lo_pp=100*fmean(lo),le1m_macro_hi_pp=100*fmean(hi))
            result.append(row)
    return result


def read_bounds(b):
    result = []
    for init in ("sgbm","photo"):
        for key,ps in groups():
            agg = lambda name:sum(int(b.cover[p,init][name]) for p in ps)
            q,n = agg("q"),agg("fixed")
            def hits(mode):
                return [sum(col) for col in zip(*(successes(b.row(49,p,f"{init}/read/{mode}"))
                                                  for p in ps),strict=True)]
            for base,model in [("raw","zero"),("raw","G"),("zero","G"),("zero","N"),
                               ("zero","M"),("zero","X")]:
                ex_a = 0 if base=="raw" else agg(base+"_on_q")-n
                ex_b = agg(model+"_on_q")-n
                out = dict(init=init,group=key,base=base,new=model,Q=q,F=n,
                           base_extra=ex_a,new_extra=ex_b)
                for tag,a,c in zip(MEASURES,hits(base),hits(model),strict=True):
                    out[tag+"_net"] = c-a
                    out[tag+"_lo"] = c-a-ex_a
                    out[tag+"_hi"] = c-a+ex_b
                result.append(out)
    return result


def supply(b):
    """Per-pair candidate contingency tables. Four-slot union permits paired recovery."""
    result = []
    for p in PAIRS:
        for (pair,m,layer),x in b.rows[56].items():
            if pair!=p or m!="old":
                continue
            a,t,u,z,neg = [b.row(56,p,v,layer) for v in ("old","T","old_T","Z","X")]
            n = int(a["n"])
            require(all(int(v["n"])==int(v["found"])==int(v["complete"])==n for v in (a,t,u,z,neg)),p,layer)
            require([int(v["slots"]) for v in (a,t,u)]==[2,2,4],p,layer)
            out = dict(pair=p,layer=layer,n=n)
            for v in (a,t,u,z,neg):
                require(0<=int(v["half"])<=int(v["one"])<=int(v["two"])<=n,p,layer)
            for k in ("half","one","two","meter"):
                aa,tt,uu = [int(v[k]) for v in (a,t,u)]
                both = aa+tt-uu
                cells = (uu-aa,uu-tt,both,n-uu)
                require(min(cells)>=0 and sum(cells)==n,p,k,layer)
                for name,count in zip(("T_only","old_only","both","neither"),cells,strict=True):
                    out[k+"_"+name] = count
                out[k+"_net"] = tt-aa
            out["T_one"] = int(t["one"])
            out["old_one"] = int(a["one"])
            out["X_one"] = int(neg["one"])
            out["Z_one"] = int(z["one"])
            out["X_meter"] = int(neg["meter"])
            out["T_meter"] = int(t["meter"])
            out["old_meter"] = int(a["meter"])
            out["T_minus_old_lo_halfpx"] = int(t["half"])-int(a["two"])
            out["T_minus_old_hi_halfpx"] = int(t["two"])-int(a["half"])
            out["T_minus_Z_lo_halfpx"] = int(t["half"])-int(z["two"])
            out["T_minus_X_lo_halfpx"] = int(t["half"])-int(neg["two"])
            out["new_only_lo_halfpx"] = max(0,int(t["half"])-out["two_both"])
            out["old_only_lo_halfpx"] = max(0,int(a["half"])-out["two_both"])
            result.append(out)
    for p in PAIRS:
        d = {r["layer"]:r for r in result if r["pair"]==p}
        for total,parts in (("all",["fine","mid","gross"]),("gross",["rescued","both"]),
                            ("gross",["big","outside"]),("big",["inside","rim"])):
            for name in d[total]:
                if name in {"layer","pair","new_only_lo_halfpx","old_only_lo_halfpx"}:
                    continue
                require(d[total][name]==sum(d[r][name] for r in parts),p,name,total)
    for layer in ("all","fine","mid","gross","rescued","both","big","inside","rim","outside"):
        for key,ps in groups():
            if len(ps)==1:
                continue
            items = [r for r in result if r["pair"] in ps and r["layer"]==layer]
            require(len(items)==len(ps),layer,key)
            out = dict(pair=key,layer=layer)
            out.update({k:sum(v[k] for v in items) for k in items[0] if k not in out})
            result.append(out)
    return result


def missing56(b,supply_rows):
    """Outcomes outside F are unrestricted. Missing candidate counts as a miss."""
    totals = {v["pair"]:v for v in supply_rows if v["layer"]=="all"}
    result = []
    for key,ps in groups():
        n = sum(b.count(p) for p in ps)
        s = sum(b.matched(p) for p in ps)
        found = sum(t["any_peak"]["T"] for p in ps for t in b.blocks(56,p))
        for k in ("one","meter"):
            observed = totals[key][k+"_net"]
            result.append(dict(group=key,metric=k,Y=n,F=s,peak=found,net=observed,
                               lo=observed-(n-s),hi=observed+(found-s),
                               union_lo=totals[key][k+"_T_only"],
                               union_hi=totals[key][k+"_T_only"]+found-s))
    return result


def run(b):
    counts = supply(b)
    return {"denominators.csv":dump(denom(b)), "switch.csv":dump(switch_bounds(b)),
            "readout.csv":dump(read_bounds(b)), "supply.csv":dump(counts),
            "missing56.csv":dump(missing56(b,counts))}
