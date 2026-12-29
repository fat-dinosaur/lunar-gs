"""Paired contrasts. All depth gains are old MAE minus new MAE, in millimetres."""
from tables import PAIRS, groups, successes, require, close, dump, fmean, fsum
from support import SWITCHES

LAYERS = ("all","fine","mid","gross")
COMPARE = list(SWITCHES)
for init in ("sgbm","photo"):
    for kind,left,right in [("center","raw","T"),("center","raw","N"),("center","raw","M"),
                            ("center","raw","G"),("center","T","G"),("read","raw","zero"),
                            ("read","raw","G"),("read","zero","G")]:
        COMPARE.append((49,init+"/"+kind+"/"+left,init+"/"+kind+"/"+right))
for e,methods in (
        (53,"raw:G raw:N raw:C raw:B96 raw:B48 raw:photo"),
        (54,"raw:IP raw:AS raw:AL raw:IL IP:AP IP:AS IP:AL IP:IL AP:AQ AQ:AS AM:AS IS:AS "
            "AS:AL IS:IL IL:AL BL:AL"),
        (55,"raw:N raw:G raw:PL G:J IP:PL PL:K PL:N IP:N G:O9")):
    COMPARE.extend((e,*s.split(":")) for s in methods.split())


def root(first,rest):
    """Weight of first stratum at tie, with other weights held in fixed proportions."""
    return -rest/(first-rest) if first*rest<0 else None


def average(values,weights):
    require(len(values)==len(weights) and min(weights)>=0,"weights")
    return fsum(t*w for t,w in zip(values,weights,strict=True))/sum(weights) if sum(weights) else None


def contrast(b,e,a,c,layer):
    ktype = ("selected" if e==53 and (e,a,c) in SWITCHES else
             "changed" if (e,a,c)==(55,"G","N") else
             "beyond" if e==54 and (a,c) in (("AS","AL"),("IS","IL")) else "all")
    out = dict(exp=e,base=a,new=c,layer=layer)
    n,k,g = {},{},{}
    net = []
    for p in PAIRS:
        x,y = [b.row(e,p,m,layer) for m in (a,c)]
        n[p] = int(x["n"])
        require(n[p]==int(y["n"])>0,e,p,layer)
        g[p] = (float(x["mae"])-float(y["mae"]))*1000
        if abs(g[p])<1e-10:
            g[p] = 0.
        k[p] = (int(y["selected"])-int(x["selected"]) if ktype=="selected" else
                int(y["changed"]) if ktype=="changed" else
                int(x["beyond"]) if ktype=="beyond" else n[p])
        diff = [t-f for f,t in zip(successes(x),successes(y),strict=True)]
        require(max(map(abs,diff))<=k[p]<=n[p],p,e,a,c,layer)
        if not k[p]:
            close(g[p],0.,p,e,a,c,layer)
        net.append(diff)
    pooled = lambda ps: average([g[p] for p in ps],[n[p] for p in ps])
    macro = lambda ps: fmean(g[p] for p in ps)
    ps = dict(groups())
    out.update(n=sum(n.values()),macro=macro(PAIRS),pooled=pooled(PAIRS),win=sum(z>0 for z in g.values()))
    out.update(g)
    for s in "ABC":
        out.update({s+"_pooled":pooled(ps[s]),"no_"+s+"_pooled":pooled(ps["drop_"+s]),
                    "no_"+s+"_macro":macro(ps["drop_"+s])})
    out.update(no_B30_macro=macro([p for p in PAIRS if p!="B_30"]),
               B_fraction=sum(n[p] for p in ps["B"])/out["n"],
               B_tie=root(out["B_pooled"],out["no_B_pooled"]))
    for field,v in zip(("le1m","le20mm","le1px"),zip(*net,strict=True),strict=True):
        out[field+"_net"] = sum(v)
    out.update(active_rule=ktype,active=sum(k.values()))
    for name,q in (("macro",fmean(k[p]/n[p] for p in PAIRS)),("pooled",sum(k.values())/out["n"])):
        out["q_"+name] = q
        out["safe_"+name] = abs(out[name])/2
        out["conditional_"+name] = abs(out[name])/(2*q) if q else None
    return out


def run(b):
    require(len(set(COMPARE))==len(COMPARE),"repeated")
    rows = [contrast(b,e,a,c,l) for e,a,c in COMPARE for l in LAYERS]
    for i in range(0,len(rows),len(LAYERS)):
        r = rows[i]
        subs = rows[i+1:i+4]
        close(r["pooled"],average([s["pooled"] for s in subs],[s["n"] for s in subs]))
        for k in ("le1m_net","le20mm_net","le1px_net","active"):
            require(r[k]==sum(s[k] for s in subs),i,k)
    return {"effects.csv":dump(rows)}
