"""Restrict the noise segment by two orthogonal Fourier wedges, without a signal prior."""
import math
import numpy as np
from .operators import N, need

LEVEL=7.
BINS=128
grid=np.arange(N)
absfreq=np.minimum(grid,N-grid)
kx=2*np.pi*grid/N
symbol=16+12*np.cos(kx)+2*np.cos(2*kx)
BASE=.65*np.outer(symbol,symbol)/330.
RATIO=(1.5*symbol)**2*330/201670
# A mask invariant under joint sign reversal contributes its full count of real coordinates.
ROW=absfreq[:,None]
COL=absfreq[None,:]
LOW=(ROW>=20)&(COL>=1)&(COL<=10)
HIGH=(ROW>=1)&(COL>=21)
need(np.all(RATIO[1:11]>1) and np.all(RATIO[21:33]<1),"opposite monotonicity")


def window(y):
    """Return outward endpoints on a dyadic grid. An empty set falls back to [0,1]."""
    z=abs(np.fft.fft2(y,norm="ortho")/BASE)**2
    lo,hi=0,BINS
    for m,increase in [(LOW,True),(HIGH,False)]:
        df=int(m.sum())
        required=df-2*math.sqrt(df*LEVEL)
        p=(z*m).sum(axis=0)
        denom=1+(np.arange(BINS+1)/BINS)[:,None]*(RATIO-1)
        ids=np.where((p[None,:]/denom).sum(axis=1)>=required-1.e-9)[0]
        if not ids.size:
            return 0.,1.
        if increase:
            hi=min(BINS,int(ids[-1])+1)
        else:
            lo=max(0,int(ids[0])-1)
    return (lo/BINS,hi/BINS) if lo<=hi else (0.,1.)
