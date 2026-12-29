"""Auxiliary unaggregated 5x5 SAD on the original edge cohort, never used to select."""
from predict import images, need, np
from migration import responses, count


def diagnostics(key,info,regions,states,y,x):
    left,right,vl,vr,_ = images(key,info)
    old = states["base"]
    e = old.gross & old.edge
    xx,yy = x[e],y[e]
    d = np.arange(32,68)
    # Keep all required supports. Every location is tested using the same 36 costs.
    need((xx>=69).all() and (xx+2<left.shape[1]).all(),"horizontal support")
    need((yy>=2).all() and (yy+2<left.shape[0]).all(),"vertical support")
    sad = np.zeros((len(xx),len(d)),np.int32)
    ok = np.ones_like(sad,dtype=bool)
    for j in range(-2,3):
        for i in range(-2,3):
            u,v = xx+i,yy+j
            r = u[:,None]-d
            ok &= vl[v,u,None] & vr[v[:,None],r]
            sad += abs(left[v,u,None].astype(np.int16)-right[v[:,None],r].astype(np.int16))
    valid = ok.all(axis=1)
    raw = (old.code[e].astype(int)+8)//16
    v0 = sad[np.arange(len(xx)),raw-32]
    v32 = sad[:,:32].min(axis=1)
    v48 = sad[:,16:32].min(axis=1)
    # Strict point minimum among 5 consecutive integer disparities (radius two).
    neighbors = sad[np.arange(len(xx))[:,None],raw[:,None]+[-2,-1,1,2]-32]
    near = neighbors.min(axis=1)
    r = []
    types = dict(total=np.ones_like(e),**responses(states))
    for area,q in regions.items():
        for k,c in types.items():
            sel = (q&c)[e]
            t = sel & valid
            z = dict(area=area,origin=k,n=count(sel),usable=count(t),unavailable=count(sel,~valid),
                     zero=count(t,v0==0),constant=count(t,np.ptp(sad,axis=1)==0),
                     strict=count(t,near>v0),tie_local=count(t,near==v0),inferior=count(t,near<v0),
                     sum_old=int(v0[t].sum()))
            for label,w in (("32",v32),("48",v48)):
                z["better_"+label] = count(t,w<v0)
                z["tied_"+label] = count(t,w==v0)
                z["worse_"+label] = count(t,w>v0)
                z["sum_best_"+label] = int(w[t].sum())
                need(sum(z[p+label] for p in ("better_","tied_","worse_"))==z["usable"],"cost")
            z["both_flat"] = count(t,v0==0,np.ptp(sad,axis=1)==0)
            r.append(z)
    return r
