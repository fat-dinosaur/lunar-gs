"""No external data. Independent, direct sliding-window implementation."""
import argparse
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from search56 import Search

def ref(image,valid,indices,lo,hi,binary,max_slopes):
    h,w=image.shape[1]-4,image.shape[2]
    def feature(a,v):
        win=sliding_window_view(np.pad(a,((0,0),(2,2))), (5,5)).reshape(h,w,25)
        ok=sliding_window_view(np.pad(v,((0,0),(2,2))), (5,5)).all(axis=(-2,-1))
        delta=win-win[:,:,12:13]
        vals=np.delete(delta,12,axis=2)
        if binary:
            desc=vals>0
        else:
            threshold=.25*np.median(np.abs(vals),axis=2,keepdims=True)
            desc=np.concatenate([vals>threshold,vals< -threshold],axis=2)
        g=(win[:,:,[13,17]]-win[:,:,[11,7]])*.5
        return ok,desc,g/np.sqrt((g*g).sum(axis=2,keepdims=True)+(1/255.)**2)
    a,b,g=feature(image[0],valid[0])
    c,d,l=feature(image[1],valid[1])
    yy,xx=np.indices(a.shape)
    def point(dd):
        u=xx-dd
        index=yy,u.clip(0,w-1)
        chosen=a&c[index]&(u>=0)
        term=(b!=d[index]).mean(axis=2)
        if not binary:
            term=.75*term+.125*(1-(g*l[index]).sum(axis=2))
        value=np.floor(1024*term+.5).astype(int)
        return chosen,np.where(chosen,value,1024)
    out=np.full((len(indices),2,hi-lo+1),np.inf)
    for m,q in enumerate([np.zeros_like(xx),(xx+4)//8,-((xx+4)//8),
                          (yy+4)//8,-((yy+4)//8)][:max_slopes]):
        for di in range(lo,hi+1):
            for label in np.unique(q.ravel()[indices]):
                ok,val=point(di+q-label)
                for k in np.flatnonzero(q.ravel()[indices]==label):
                    y,x=divmod(int(indices[k]),w)
                    if not ok[y,x]:
                        continue
                    for pos,r in enumerate((7,15)):
                        s=np.s_[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
                        n=(2*r+1)**2
                        if 4*ok[s].sum()>=3*n:
                            loss=val[s].sum()+(n-val[s].size)*1024
                            out[k,pos,di-lo]=min(out[k,pos,di-lo],loss*8+m)
    result=np.empty((len(indices),4,5),int)
    for k in range(len(indices)):
        skip=None
        for col,(pos,diverse) in enumerate([(0,False),(1,True),(1,False),(0,True)]):
            costs=[(int(x//8),j+lo,int(x%8)) for j,x in enumerate(out[k,pos])
                   if np.isfinite(x) and not (diverse and skip and abs(j+lo-skip)<3)]
            if not costs:
                result[k,col]=[-1,-1,-1,0,0]
            else:
                loss,z,s=min(costs)
                result[k,col]=z,s,loss,sum(item[0]==loss for item in costs),len(costs)
                if col==0:
                    skip=z
    return result

def check(lib):
    search=Search(lib)
    rng=np.random.default_rng(5601)
    h,w=42,64
    valid=np.ones((2,h+4,w),bool)
    cases=0
    for j in range(4):
        if j==0:
            a=np.full(valid.shape,.25)
        else:
            a=rng.integers(0,401,size=valid.shape)/400.
        if j==1:
            a[1]=np.roll(a[0],-9,axis=1)
        v=valid.copy()
        if j==3:
            v[1,10:13,21:23]=False
            v[0,32:,31]=False
        ids=w*np.array([0,11,18,20,20,24,34,41])+np.array([16,23,34,35,36,41,48,63])
        u,t=search.run(a,v,ids,5,14)
        c,=search.run(a,v,ids,5,14,True)
        for got,binary,limit in ((c,True,1),(u,False,1),(t,False,5)):
            want=ref(a,v,ids,5,14,binary,limit)
            np.testing.assert_array_equal(got,want)
            cases+=len(ids)*4
        if j==0:
            assert t[3,0,3]==10 and t[3,0,0]==5 and t[3,1,0]==8
        if j==1:
            assert t[3,0,0]==9
    # Force many integral wraparounds. Natural costs fit in a 31x31 rectangle.
    a=np.full((2,100,768),.5)
    v=np.ones_like(a,dtype=bool)
    v[1,:,:500]=False
    s,t=search.run(a,v,np.array([53*768+530,53*768+120]),4,9)
    assert t[0,0,2]==128*225 and t[0,2,2]==128*961
    assert (t[1,:,0]==-1).all()
    print(cases,'direct peak checks, wrap and no-candidate controls passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lib',type=Path)
    check(p.parse_args().lib)
