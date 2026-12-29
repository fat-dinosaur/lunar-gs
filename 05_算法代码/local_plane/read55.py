"""E055 single-strip readout. No scan, score masks, station or lamp labels."""
import numpy as np
from read54 import atlas,plane
from trial51 import need

# Offsets are source pixel minus query pixel, columns first, image y is downward.
STEP=np.array([(x,y) for y in range(-1,2) for x in range(-1,2)],int)
MID=4
ORDER=np.array([4,0,1,2,3,5,6,7,8],int)
WINDOW=np.array([(x,y) for y in range(-3,4) for x in range(-3,4)],int)
CRESCENT=[WINDOW[np.max(abs(WINDOW-e),axis=1)>3] for e in STEP]
OLD=('raw','IP','IQ','IW','IS','IL','BL')
NEW=('R','RL','P','PL','C','CL','WL','K','H','M','ML','D','DL','G','GL','J','JL',
     'Y','N','U','F','V')
ORACLES=('O9','OG','OA')
AUX=('switched','large','candidates','source_ids','eligible','weights','support_count',
     'old_disparity','gathered')
MODES=OLD+NEW+ORACLES

def average(t,w):
    # Exactly nine positive-or-empty weights per row, including the center.
    s=w.sum(axis=1)
    need(np.all(s>0),'no retained candidate')
    return (t*w).sum(axis=1)/s

def median(t,w):
    k=np.argsort(t,axis=1,kind='stable')
    s=np.take_along_axis(w,k,axis=1)
    j=np.argmax(2*np.cumsum(s,axis=1)>=s.sum(axis=1,keepdims=True),axis=1)
    return t[np.arange(len(t)),k[np.arange(len(t)),j]]

def gather(y,x,idx,board):
    h,w=board.shape
    row=y[:,None]+STEP[:,1]
    col=x[:,None]+STEP[:,0]
    ok=(row>=0)&(row<h)&(col>=0)&(col<w)
    ids=np.where(ok,idx[row.clip(0,h-1),col.clip(0,w-1)],-1)
    live=ids!=-1
    need(live[:,MID].all(),'missing center')
    # Invalid slots are padded with the query, always gated by live.
    return np.where(live,ids,ids[:,MID,None]),live

def evaluate_neighbours(raw,original,adj,grad,ids,live):
    # b, first, c and p in disparity pixels, all on the same support.
    b,first,c=raw[ids],original[ids],adj[ids]
    g=grad[ids]
    p=c-(g*STEP).sum(axis=-1)
    pred_back=c[:,MID,None]+(g[:,MID: MID+1]*STEP).sum(axis=-1)
    need(np.all(p>0),'invalid intersection')
    kernel=-.5*np.sum(STEP**2,axis=1)/(1.8**2)
    spatial=np.exp(kernel)*live
    w=np.exp(kernel*(c/p)**2)*live
    agree=abs(p-c[:,MID,None])<=.8
    keep=agree&live
    both=keep&(abs(pred_back-c)<=.8)
    agree_b=live&(abs(b-b[:,MID,None])<=.8)
    start=b[:,MID]
    def trim(v):
        return v.clip(start-.8,start+.8)
    iw=average(p,w)
    results={'R':average(b,spatial),'P':average(first,spatial),'C':average(c,w),
             'WL':trim(iw),'K':average(p.clip(start[:,None]-.8,start[:,None]+.8),w),
             'H':trim(.5*(iw+c[:,MID])),'M':median(p,w),'D':average(p,w*agree_b),
             'G':average(p,w*keep),'J':average(p,w*both)}
    for name in 'RPCMDGJ':
        results[name+'L']=trim(results[name])
    return results,p,g,w,keep,both,b,iw

def sample(photo,valid,row,col,disparity):
    """Horizontal linear interpolation. Require both taps even at an integer."""
    h,w=photo.shape
    xr=col-disparity
    good=(row>=0)&(row<h)&(xr>=0)&(xr<w-1)&(disparity>0)
    row=row.clip(0,h-1)
    j=np.floor(xr).astype(int).clip(0,w-2)
    good&=valid[row,j]&valid[row,j+1]
    return good,photo[row,j]+(xr-j)*(photo[row,j+1]-photo[row,j])

def gray(photo,valid,y,x,p,live):
    ok,r=sample(photo[1],valid[1],y[:,None],x[:,None],p)
    loss=np.where(ok&live,abs(r-photo[0,y,x,None]),np.inf)
    k=ORDER[np.argmin(loss[:,ORDER],axis=1)]
    return p[np.arange(len(y)),k]

def centered(a):
    a=a-a.mean(axis=1,keepdims=True)
    sd=np.sqrt((a*a).mean(axis=1))
    return a/np.maximum(1.e-12,sd[:,None]),sd>=1/255.

def evidence(photo,valid,y,x,p,g,j,full):
    """Both correlations evaluated on precisely the same left pixels."""
    xy=WINDOW if full else CRESCENT[j]
    r,c=y[:,None]+xy[:,1],x[:,None]+xy[:,0]
    h,w=photo.shape[1:]
    ok=((r>=0)&(r<h)&(c>=0)&(c<w)).all(axis=1)
    ry,cx=r.clip(0,h-1),c.clip(0,w-1)
    light,lab=centered(photo[0,ry,cx])
    ok&=lab&valid[0,ry,cx].all(axis=1)
    cor=[]
    for k in (MID,j):
        d=p[:,k,None]+g[:,k,0,None]*xy[:,0]+g[:,k,1,None]*xy[:,1]
        good,v=sample(photo[1],valid[1],r,c,d)
        right,lit=centered(v)
        ok&=good.all(axis=1)&lit
        cor.append((light*right).mean(axis=1).clip(-1,1))
    gain=cor[1]-cor[0]
    return np.where(ok&(cor[1]>=.75)&(gain>=.15),gain,-np.inf)

def switches(photo,valid,y,x,p,g,w,keep,both,res):
    """Select a supported distant contributor only when it predicts the held-out strip."""
    live=w>0
    alt=live&~keep
    agree=np.zeros_like(alt)
    u,f=np.full_like(p,-np.inf),np.full_like(p,-np.inf)
    for j in range(9):
        rows=np.flatnonzero(alt[:,j])
        if not len(rows):
            continue
        agree[rows,j]=(((abs(p[rows]-p[rows,j,None])<=.8)&live[rows]).sum(axis=1)>=2)
        u[rows,j]=evidence(photo,valid,y[rows],x[rows],p[rows],g[rows],j,False)
        rr=rows[agree[rows,j]]
        if len(rr):
            f[rr,j]=evidence(photo,valid,y[rr],x[rr],p[rr],g[rr],j,True)
    n=np.where(agree,u,-np.inf)
    take=np.any(np.isfinite(n),axis=1)
    for name,score in [('N',n),('U',u),('F',f)]:
        changed=np.isfinite(score).any(axis=1)
        value=res['G'].copy()
        if changed.any():
            rows=np.flatnonzero(changed)
            choice=score[rows].argmax(axis=1)
            band=abs(p[rows]-p[rows,choice,None])<=.8
            value[rows]=average(p[rows],w[rows]*band)
        res[name]=value
    res['V']=np.where(take&(both.sum(axis=1)<3),res['N'],res['J'])
    return take

def strips(photo,valid,board,active,query,fit,old,batch=12000):
    need(photo.shape==valid.shape==(2,*board.shape) and active.shape==query.shape==board.shape
         and not (query&~active).any() and np.isfinite(photo).all(),'support')
    need(fit.shape==(int(active.sum()),3,20) and query.any(),'fit')
    raw=board[active]
    orig,_=plane(raw,fit[:,0],False)
    c,g=plane(raw,fit[:,0],True)
    idx=atlas(active)
    y,x=np.nonzero(query)
    need(np.array_equal(board[query],old['raw']) and
         np.array_equal(c[idx[y,x]],old['IQ']) and
         np.array_equal(orig[idx[y,x]],old['IP']),'old inputs')
    photo=photo.astype(float,copy=False)
    chunks=[]
    for start in range(0,len(y),batch):
        s=slice(start,start+batch)
        a,b=y[s],x[s]
        ids,live=gather(a,b,idx,board)
        res,p,gr,w,keep,both,initial,iw=evaluate_neighbours(raw,orig,c,g,ids,live)
        need(np.allclose(iw,old['IW'][s],rtol=2.e-14,atol=1.e-13),'old finite footprint')
        res['Y']=gray(photo,valid,a,b,p,live)
        switched=switches(photo,valid,a,b,p,gr,w,keep,both,res)
        need(set(res)==set(NEW) and all(np.isfinite(z).all() and (z>0).all()
                                        for z in res.values()),'invalid read')
        res.update(switched=switched,large=((abs(initial-initial[:,MID,None])>5)&live).any(axis=1),
                   candidates=p,source_ids=np.where(live,ids,-1).astype('int32'),
                   eligible=keep,weights=w,support_count=live.sum(axis=1).astype('uint8'),
                   old_disparity=initial,gathered=np.any(~keep&live,axis=1))
        chunks.append(res)
    return {k:np.concatenate([c[k] for c in chunks]) for k in NEW+AUX}
