"""Independent E032 sampler, Pearson verification and conditional cell bounds."""
from itertools import product
import numpy as np
from origin import check, SHIFT

PHASE = [(-64,-44,-20,0,20,44,64), (-54,-32,-10,10,32,54)]
XY = np.array([p for a in PHASE for p in product(a, repeat=2)], dtype=float)
C = .003
T = .96
EPS = 1e-9
PARTS = (slice(0,49), slice(49,85))


def points(k,delta):
    return XY[:,0]+delta[0], XY[:,1]+(256*k+delta[1])


def lookup(block,u,v):
    """Strictly inside an all-valid window with an extra halo, or abort."""
    image, top, left = block
    x, y = u-left, v-top
    nr,nc = image.shape
    check(np.all((x >= .5) & (x < nc-1.5) & (y >= .5) & (y < nr-1.5)), "no image halo")
    i, j = x.astype(np.intp), y.astype(np.intp)
    dx, dy = x-i, y-j
    a, b = image[j,i], image[j+1,i]
    lo = a + dx*(image[j,i+1]-a)
    hi = b + dx*(image[j+1,i+1]-b)
    value = lo + dy*(hi-lo)
    p, q = np.floor(x+.5).astype(np.intp), np.floor(y+.5).astype(np.intp)
    # Maximal horizontal and vertical edge increments in the nearest 3x3.
    y0 = image[q-1,p-1], image[q-1,p], image[q-1,p+1]
    y1 = image[q,p-1], image[q,p], image[q,p+1]
    y2 = image[q+1,p-1], image[q+1,p], image[q+1,p+1]
    gx = np.maximum.reduce([abs(row[c+1]-row[c]) for row in (y0,y1,y2) for c in (0,1)])
    gy = np.maximum.reduce([abs(b-a) for row1,row2 in ((y0,y1),(y1,y2)) for a,b in zip(row1,row2)])
    check(np.isfinite(value+gx+gy).all(), "non-finite near pixel")
    return value,gx,gy


def sample(cam,block,k,delta,h):
    x,y = points(k,delta)
    hit = cam.project(x, y, h[:,None], min_margin=64.)
    check(np.all(hit.valid & (hit.margin>=64.01)), "partial geometric support")
    return lookup(block,hit.sample,hit.line)


def dot(a,b):
    return np.einsum("ij,ij->i",a,b) / a.shape[1]


def rms(a):
    return np.sqrt(dot(a,a))


def phase_stats(a,b):
    """Pearson with independent exchange order and per-track RMS."""
    a = a - a.mean(axis=1)[:,None]
    b = b - b.mean(axis=1)[:,None]
    d, e = rms(a), rms(b)
    check(np.all((d>0.) & (e>0.)), "undefined correlation")
    rho = dot(a,b)/(d*e)
    reverse = np.mean((b/e[:,None])*(a/d[:,None]), axis=1)
    return rho,d,e,reverse


def original_radius_contribution(r,d):
    t = (r+EPS)/np.maximum(d-EPS,EPS)
    return np.where((t < 1.) & (d > 2*EPS), 2*np.sin(.5*np.arcsin(t.clip(0.,1.))), 2.)


def turning(d,r):
    # Find least possible cosine to centre, restricting radius-vector norm >= C.
    # If the unconstrained tangent would have length < C, use norm C instead.
    length = np.maximum(C,np.sqrt(np.maximum(0.,(d-r)*(d+r))))
    return np.arccos(((d*d+length*length-r*r)/(2*d*length)-EPS).clip(-1.,1.))


def bounds(rho,d,e,ra,rb):
    contrast = np.minimum(d+ra,e+rb)
    gap = np.maximum(0., np.sqrt(np.maximum(0.,2.-2.*(rho+EPS))) -
                     original_radius_contribution(ra,d) - original_radius_contribution(rb,e))
    legacy = np.minimum(1.,1.-.5*gap**2+EPS)
    angle = np.arccos((rho+EPS).clip(-1.,1.))
    remain = np.maximum(0.,angle-turning(d,ra+EPS)-turning(e,rb+EPS))
    tighter = np.minimum(1.,np.cos(remain)+EPS)
    return legacy,contrast,tighter


def measure(a,b,half=.25):
    """One row per offset, with one column per phase."""
    fields = []
    for sl in PARTS:
        x,s,t = (q[:,sl] for q in a)
        y,u,v = (q[:,sl] for q in b)
        corr,d,e,other = phase_stats(x,y)

        def err(gx,gy,pad):
            return rms((.84*half+pad)*gx+(.027*half+pad)*gy+EPS)

        chord,possible,angle = bounds(corr,d,e,err(s,t,.02),err(u,v,.02))
        _,inner,table = bounds(corr,d,e,err(s,t,1e-6),err(u,v,1e-6))
        fields.append(dict(corr=corr, contrast=np.minimum(d,e), swap=abs(corr-other),
                           upper=chord, max_contrast=possible, angle=angle,
                           table=table, table_contrast=inner))
    r = {key:np.column_stack([t[key] for t in fields]) for key in fields[0]}
    r["score"] = np.where(r["contrast"].min(1) >= C, r["corr"].min(1), np.nan)
    r["possible"] = ((r["upper"] >= T) & (r["max_contrast"] >= C)).all(1)
    r["flags"] = np.zeros_like(r["corr"],dtype=np.uint8)  # only after full support checks
    return r


def batch_grid(cams,blocks,k,h,scenarios,half=.25):
    check(len(h)>0, "empty grid")
    collect = {name:[] for name in scenarios}
    for off in range(0,len(h),384):
        z = h[off:off+384]
        fixed = sample(cams[0],blocks[0],k,(0,0),z)
        for name in scenarios:
            target = sample(cams[1],blocks[1],k,SHIFT[name],z)
            collect[name].append(measure(fixed,target,half))
    return {name:{key:np.concatenate([r[key] for r in parts]) for key in parts[0]}
            for name,parts in collect.items()}


def local_peaks(score):
    """Plateau and endpoint-inclusive comparison against nearest unequal neighbours."""
    y = np.where(np.isfinite(score),score,-np.inf)
    # Isolated maxima first. Flat candidates are checked independently.
    prev = np.r_[-np.inf,y[:-1]]
    after = np.r_[y[1:],-np.inf]
    peaks = [[int(i),int(i)] for i in np.flatnonzero((y>prev)&(y>after))]
    for i in np.flatnonzero((y>prev)&(y==after)):
        j=int(i)
        while j+1<len(y) and y[j+1]==y[i]:
            j+=1
        if y[j]>after[j]:
            peaks.append([int(i),j])
    return sorted(peaks)


def midpoint_indices(peaks,risk,n):
    steps = {risk-1,risk}
    for i,j in peaks:
        steps.update((i-1,j))
    return np.asarray(sorted(t for t in steps if 0<=t<n-1),dtype=int)


def bound_profile(r,kind):
    ct = r["table_contrast" if kind=="table" else "max_contrast"]
    return np.where(ct.min(1)+EPS>=C, r[kind].min(1), -np.inf)
