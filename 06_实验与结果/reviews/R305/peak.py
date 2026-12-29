"""Second post-hoc check: stability across all four lower extensions and SAD caveat."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import np, HERE, images, need
from data import locked,station
from report import render


def measure(key,states,y,x,region,info):
    old = states["base"]
    arms = ("H32","H48","N32","N48")
    mask = region & old.gross & old.edge
    codes = np.stack([states[a].code for a in arms])
    for arm in arms:
        mask &= states[arm].gross & ~states[arm].edge
    mask &= np.ptp(codes,axis=0)<=16
    if not mask.any():
        return np.empty((0,7),int)
    codes = codes[:,mask]
    x,y = x[mask],y[mask]
    l,r,vl,vr,_ = images(key,info)
    # Precedence fixed as H32 for the centre. Check a 5x5 image-only proxy.
    integer = (codes[0].astype(int)+8)//16
    rows = np.arange(len(x))
    d = np.arange(32,68)
    sad = np.zeros((len(x),len(d)),np.int32)
    ok = np.ones_like(sad,bool)
    for j in range(-2,3):
        for i in range(-2,3):
            u,v = x+i,y+j
            q = u[:,None]-d
            ok &= vl[v,u,None] & vr[v[:,None],q]
            sad += abs(l[v,u,None].astype(np.int16)-r[v[:,None],q].astype(np.int16))
    c = integer-32
    use = ok.all(axis=1)&(c>=2)&(c+2<len(d))
    cost = sad[rows,c]
    neighbors = sad[rows[:,None],(c[:,None]+[-2,-1,1,2]).clip(0,len(d)-1)]
    best = sad.min(axis=1)
    before = sad[rows,(old.code[mask].astype(int)+8)//16-32]
    return np.column_stack((codes[0],np.ptp(codes,axis=0),use,
                            use & (cost<neighbors.min(axis=1)),use & (cost==best),
                            use & (cost==best) & ((sad==best[:,None]).sum(axis=1)==1),
                            use & (cost<before)))


def summarize(key,z):
    row = dict(pair=key,n=len(z),identical=int((z[:,1]==0).sum()),usable=int(z[:,2].sum()),
               strict=int(z[:,3].sum()),best=int(z[:,4].sum()),unique_best=int(z[:,5].sum()),
               beats_old=int(z[:,6].sum()))
    for p in (0,25,50,75,100):
        row[f"H32_p{p}_px"] = np.percentile(z[:,0],p)/16 if len(z) else None
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    seal,info,rows = locked()
    results = []
    records = []
    for s in "ABC":
        for k,areas,states,y,x,*_ in station(s,seal,info,rows):
            values = measure(k,states,y,x,areas["lower"],info)
            records.append(values)
            results.append(summarize(k,values))
            del states
    results.append(summarize("ALL",np.concatenate(records)))
    path = HERE/"peak.csv"
    text = render(results)
    if args.create:
        with path.open("x",encoding="utf-8",newline="") as f:
            f.write(text)
    else:
        need(path.read_text(encoding="utf-8")==text,"peak table")
    print(text)


if __name__=="__main__":
    main()
