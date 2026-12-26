"""A second same-image interval, using central lower quantiles at fixed masks."""
import numpy as np
from scipy.special import chdtri
from guarded_detail.segments import LOW,HIGH,BASE,RATIO,ROW,COL

CHEAP=(ROW>=17)&(COL>=1)&(COL<=10)


def interval(y):
    power=abs(np.fft.fft2(y,norm="ortho")/BASE)**2
    ends=[]
    for decreasing,mask in ((False,HIGH),(True,CHEAP)):
        # Under arbitrary signal the lower tail cannot exceed the central lower tail.
        level=chdtri(int(mask.sum()),1.-.01/(2*4))-1.e-8
        p=(power*mask).sum(axis=0)
        left,right=0.,1.
        for _ in range(20):
            mid=(left+right)*.5
            ok=(p/(1.+mid*(RATIO-1.))).sum()>=level
            if ok==decreasing:
                left=mid
            else:
                right=mid
        ends.append(right if decreasing else left)
    return tuple(ends) if ends[0]<=ends[1] else (0.,1.)
