"""只解释 test74 中已冻结的斜面失败。不改变候选、斜率、样本或读出。"""
import sys
from pathlib import Path
import numpy as np
from test74 import m, pair, cv2


def explain():
    left,right,truth = pair(.12,-.08)
    slope = np.broadcast_to([.12,-.08],truth.shape+(2,))
    p = m.photo_candidates(left,right)
    result = m.match(p,slope,details=True)
    y,x = np.mgrid[10:86,160:496].reshape(2,-1)
    raw = p.candidates[y,x,0]
    lost = abs(result.disparity[y,x]-truth[y,x]) > 1
    assert len(x) == 25536 and lost.sum() == 1134
    close = np.zeros_like(lost)
    peak_close = close.copy()
    for k in range(4):
        take = p.usable[y,x,k]
        u,v = x[take],y[take]
        d = p.candidates[v,u,k]
        mid,peak,estimate,_ = m._patches(p,v,u,d,slope[v,u])
        close[take] |= abs(d-truth[v,u]) <= 1
        peak_close[take] |= peak & (abs(estimate-truth[v,u]) <= 1)
        # 把每条带边界的中心评分与逐行一维插值独立对照。
        for i in np.flatnonzero(np.isin(v,[31,32,63,64]) & np.isin(u,[160,370,470,495])):
            a = left[v[i]-3:v[i]+4,u[i]-3:u[i]+4]
            b = [np.interp(u[i]-d[i]+.88*np.arange(-3,4)+.08*j,
                           np.arange(right.shape[1]),right[v[i]+j]) for j in range(-3,4)]
            corr = np.corrcoef(a.ravel(),np.ravel(b))[0,1]
            np.testing.assert_allclose(corr,mid[i],atol=1.e-11,rtol=0)
    for good in (np.isfinite(raw), ~np.isfinite(raw)):
        sel = good & lost
        print('addresses, >1px, with near sample, with near strict peak, backup:',
              good.sum(),sel.sum(),(sel & close).sum(),(sel & peak_close).sum(),
              (sel & (result.winner[y,x] == -1)).sum())
    print('accepted slots on >1px',np.unique(result.winner[y,x][lost],return_counts=True))


if __name__ == '__main__':
    if not __debug__:
        sys.exit('需要开启断言')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    explain()
