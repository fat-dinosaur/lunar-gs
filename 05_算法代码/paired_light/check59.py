"""Independent scalar windows, signed contrast, missingness and one-pixel boundaries."""
import math
import numpy as np
from trial59 import choose,features,SCORES,DIRECTIONS,need

def check():
    a=np.random.default_rng(1028).random((2,44,48),dtype=np.float32)
    v=np.ones_like(a,bool)
    d=np.full((12,48),np.nan)
    d[:,12:29]=6.625
    v[1,14,21]=False
    t=features(a,v,d)
    n=0
    for y,x in zip(*np.where(np.isfinite(d))):
        rows=range(y+12,y+21)
        cols=range(x-4,x+5)
        if not all(v[1,r,c-k] for r in rows for c in cols for k in (6,7)):
            need(np.all(t[:,y,x]==-2),'invalid')
            continue
        l=[float(a[0,r,c]) for r in rows for c in cols]
        rr=[.625*float(a[1,r,c-7])+.375*float(a[1,r,c-6]) for r in rows for c in cols]
        def ref(x):
            m=sum(x)/81
            s=math.sqrt(sum((z-m)**2 for z in x)/81)
            g=math.sqrt(sum((x[i]-x[i-1])**2 for i in range(81) if i%9)/72)
            return m,s,g,[(z-m)/s for z in x]
        ml,sl,gl,al=ref(l)
        mr,sr,gr,ar=ref(rr)
        r=sum(x*z for x,z in zip(al,ar))/81
        expected=[min(ml,mr),min(sl,sr),min(gl,gr),r,min(gl,gr)*max(0,r)**2]
        need(np.allclose(t[:,y,x],expected,rtol=0,atol=1.e-13),'scalar')
        n+=1
    need(n>100,'few samples')
    e=d.copy()
    e[5,20]=np.nan
    e[6,12:29]+=1
    p=d+.2
    q=e+.2
    res=choose((d,p,t),(e,q,features(a,v,e)))
    need(res['M'][5,20]==p[5,20] and res['M'][6,20]==(p[6,20]+q[6,20])*.5,'limits')
    need(np.isnan(res['M'][3,3]) and res['fall_Xp'][6,0]==False,'missing')
    need(res['fall_Yp'][0,21] and res['Yp'][0,21]==res['M'][0,21],'no wrap')
    a[1,:,:-6]=1.-a[0,:,6:]
    d[:]=6
    anti=features(a,np.ones_like(a,bool),d)
    need(anti[3,8,22]<-.999 and anti[4,8,22]==0,'negative correlation')
    print(n,'independent windows and decisions passed')

if __name__=='__main__':
    check()
