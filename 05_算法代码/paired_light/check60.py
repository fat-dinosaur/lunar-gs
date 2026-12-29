"""Threshold endpoints, one missing light, order reversal and native stereo self-check."""
import numpy as np
from trial60 import signed,compare,need,classic

def check():
    a=dict(p0=np.array([64.,65,84,75,101,np.nan,89,np.nan]),
           p1=np.array([72.,69,75,75,192,81,np.nan,np.nan]))
    a.update(d0=a['p0'],d1=a['p1'],M=np.fmin(a['p0'],a['p1']))
    b=dict(p0=a['p1'],p1=a['p0'],d0=a['d1'],d1=a['d0'],M=a['M'])
    x,y=signed(a),signed(b)
    for k in x:
        need(np.array_equal(x[k],y[k],equal_nan=True),'order')
    need(np.array_equal(x['N4'][:7],[72,65,84,75,192,81,89]),'decision')
    need(np.array_equal(x['edge'][:7],[72,65,75,75,101,81,89]),'censoring')
    need(compare(a['d0'],a['d1'])==dict(missing=2,changed=4,common=5),'comparison')
    classic.selfcheck()
    print('direction and support checks passed')

if __name__=='__main__':
    check()
