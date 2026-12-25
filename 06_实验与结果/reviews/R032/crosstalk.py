"""New post-plan experiment. Independent synthetic inputs + symmetric-camera integer scanner."""
from fixed import F, content, record
from hashlib import sha256
from itertools import pairwise
from bisect import bisect_right
from random import Random
from math import floor
from csv import DictReader
import numpy as np

Q, T, N, CAP = 4096, 256, 33, 1024


def profiles(seed):
    rng = Random(seed)
    cx, cy = (rng.randrange(15, 18) for _ in range(2))
    lines, truth = [], []
    for row in range(N):
        # Rebuild each transition as a ramp added to the preceding plateau.
        rnd = Random(128*seed+row//4)
        plateau = F(1 if rnd.getrandbits(1) else 15, 16)
        edge = -24+F(rnd.randrange(8), 8)
        xs = set(range(-6,39))
        centers = []
        while edge <= 42:
            centers.append(edge)
            if -6 < edge < 38 or edge == -6 or edge == 38:
                xs.update([edge-F(1,16), edge+F(1,16)])
            edge += rnd.randrange(1,5)

        def value(x):
            i = bisect_right(centers,x)
            c = centers[i-1]
            start = plateau if i%2 else 1-plateau
            if x-c <= F(1,16):
                return F(1,2)+(1-2*start)*8*(x-c)
            if i < len(centers) and centers[i]-x < F(1,16):
                return F(1,2)+(2*start-1)*8*(x-centers[i])
            return 1-start

        def elevation(x):
            return -min(F(2),max(F(0),(11-max(abs(x-cx),abs(row-cy)))*F(1,4)))
        ground = [(F(x), elevation(x), value(x)) for x in sorted(xs)]
        assert all(4*abs(y[1]-x[1]) <= y[0]-x[0] and 0 <= x[2] <= 1 for x,y in pairwise(ground))
        lines.append(ground)
        truth.append([int(T*elevation(x)) for x in range(N)])
    return lines, np.array(truth)


def primitives(ground, s):
    coords = [x+s*h for x,h,g in ground]
    radiance = [g for x,h,g in ground]
    cumulative = [F(0)]
    for i,(a,b) in enumerate(pairwise(coords)):
        assert b > a
        cumulative.append(cumulative[-1]+(b-a)*(radiance[i+1]+radiance[i])/2)

    def integral(y):
        i = bisect_right(coords,y)-1
        assert 0 <= i < len(coords)-1
        d = y-coords[i]
        return cumulative[i]+d*radiance[i]+d*d*(radiance[i+1]-radiance[i])/(2*(coords[i+1]-coords[i]))

    sums = [integral(F(j,2)) for j in range(-3, 2*N+2, 2)]
    return [r-l for l,r in pairwise(sums)]


def data(seed):
    lines, truth = profiles(seed)
    raw = sha256()
    clean, blurred = [], []
    for row in lines:
        for s in (-F(1,2), F(1,2)):
            y = primitives(row, s)
            assert len(y) == N+2 and min(y) >= 0 and max(y) <= 1
            clean.append(y[1:-1])
            raw.update("".join(str(x)+";" for x in clean[-1]).encode())
            blurred.append([floor(Q*(v+(u+w-2*v)/8)+F(1,2)) for u,v,w in zip(y,y[1:],y[2:])])
    y = np.array(clean,dtype=object).reshape(N,2,N).transpose(1,0,2)
    image = np.array(blurred,dtype=np.int64).reshape(N,2,N).transpose(1,0,2)
    return y, truth, raw.hexdigest(), image


def fingerprint(*arrays):
    tag = sha256()
    for x in arrays:
        tag.update(str((x.shape,x.dtype.str)).encode())
        tag.update(x.tobytes(order="C"))
    return tag.hexdigest()


def outer(z, err):
    return np.clip(z-err,0,Q), np.clip(z+err,0,Q)


def tighten(codes, steps=8):
    low, high = outer(codes, Q//4+1)
    for _ in range(steps):
        # Unknown halos left fully free at every iteration. Integer floors/ceilings
        # go OUTWARD: continuous clean intensities need not lie on code ticks.
        def neighbor_sum(x, pad):
            y = np.pad(x,((0,0),(0,0),(1,1)),constant_values=pad)
            return y[:,:,:-2]+y[:,:,2:]
        low, high = (np.maximum(low, (8*(codes-1)-neighbor_sum(high,Q))//6),
                     np.minimum(high, (8*(codes+1)-neighbor_sum(low,0)+5)//6))
        assert (low <= high).all()
    return low, high


def groups(a,b):
    cols = [(2*i-1, 2*(i+n)-1, n, sum(b[i:i+n]), n*Q-sum(a[i:i+n]))
            for n in (1,2,4,8) for i in range(N-n+1)]
    return np.asarray(cols,dtype=np.int64).T


def events(src,dst):
    # t' = t for A->B and t' = -t for B->A. E = 7 Q e, m=7/9, M=9/7.
    l,r,s,D,E = (v[:,None] for v in src)
    c,d,t,R,S = dst
    price = np.minimum(9*D+7*S, 9*E+7*R)
    i,j = np.where((9*price < 49*Q*s) & (price < 7*Q*t))
    cost = price[i,j]
    x = np.arange(N,dtype=np.int64)[:,None]
    lowers, uppers = [], []
    for top,bot in [(7,9),(9,7)]:
        pad = (bot*cost+895)//896
        off = 32*(top-bot)*x
        lowers.append(off + (16*(bot*c[j]-top*r[i,0])+pad))
        uppers.append(off + (16*(bot*d[j]-top*l[i,0])-pad))
    return np.maximum(*lowers), np.minimum(*uppers)


def raster(a,b):
    # Sweep a running maximum of upper endpoints at each lower tick.
    # Even slots are points, odd slots stand for their entire open gaps.
    sweep = np.full((N,2*CAP+2),-CAP,dtype=np.int64)
    for src,dst,forward in ((a,b,True),(b,a,False)):
        lo,hi = events(src,dst)
        if not forward:
            lo,hi = -hi,-lo
        row, idx = np.where((lo < hi) & (hi > -CAP) & (lo < CAP))
        np.maximum.at(sweep,(row,np.maximum(0,lo[row,idx]+CAP+1)),hi[row,idx])
    reach = np.maximum.accumulate(sweep,axis=1)
    slots = np.empty((N,4*CAP+1),bool)
    ticks = np.arange(-CAP,CAP+1)
    slots[:,::2] = reach[:,:-1] <= ticks
    slots[:,1::2] = reach[:,1:-1] <= ticks[:-1]
    return slots


def propagate(slots):
    # Lipschitz radius 1/4 m = 128 half-ticks
    a = slots.copy()
    for first, last, step in ((1,N,1),(N-2,-1,-1)):
        for i in range(first,last,step):
            prefix = np.pad(a[i-step],(129,128)).cumsum()
            a[i] &= prefix[257:] > prefix[:-257]
    assert np.all(~a[:,1::2] | (a[:,0:-1:2] & a[:,2::2]))
    return a


def measure(lo,hi,truth):
    count = multi = mass = hull = sign_plus = 0
    for y in range(N):
        mask = propagate(raster(*(groups(lo[k,y],hi[k,y]) for k in range(2))))
        assert mask[np.arange(N),2*(truth[y]+CAP)].all()
        a = np.argmax(mask,axis=1)//2-CAP
        b = CAP-np.argmax(mask[:,::-1],axis=1)//2
        delta = np.maximum(a,0)+np.minimum(b,0)
        count += int(np.sum(delta != 0))
        sign_plus += int(np.sum(delta > 0))
        mass += int(np.abs(delta).sum())
        hull += int((b-a).sum())
        multi += int(np.sum(np.sum(mask[:,1:] & ~mask[:,:-1],axis=1)+mask[:,0] > 1))
    return dict(strict=count, positive=sign_plus, multi=multi, nearest_sum_m=F(mass,T),
                mean_hull_m=F(hull,N*N*T), mean_code_width=F(int((hi-lo).sum()),lo.size))


def main():
    tags = {(int(r["seed"]),r["case"]):r for r in DictReader(content("predictions.csv").splitlines())}
    risk = {(int(r["seed"]),r["case"]):r for r in DictReader(content("risk.csv").splitlines())
            if r["method"] == "linked"}
    result = {}
    for seed in (126037,126067,126089):
        clean,z,raw,obs = data(seed)
        basic = outer(obs, Q//4+1)
        sharp = np.array([[list(map(lambda x:floor(Q*x+F(1,2)),r)) for r in view]
                          for view in clean],dtype=np.int64)
        for name, codes, err in (("strong",sharp,1),("blur",obs,Q//4+1),("wrong",obs,1)):
            entry = tags[seed,name]
            assert entry["clean_integrals"] == raw and entry["data"] == fingerprint(codes,*outer(codes,err))
        print(seed, "identity OK", flush=True)
        entry = dict(raw=raw)
        for name,(lo,hi) in (("blur",basic),("coupled",tighten(obs)),("strong",outer(sharp,1))):
            assert (lo <= Q*clean).all() and (hi >= Q*clean).all()
            stats = measure(lo,hi,z)
            if name != "coupled":
                expected = risk[seed,name]
                assert stats["strict"] == int(expected["separates"]) and stats["multi"] == int(expected["multi"])
                assert abs(stats["mean_hull_m"]-F(expected["mean_hull_m"])) < F(1,10**11)
            entry[name] = stats
            print(seed,name,stats,flush=True)
        result[seed] = entry
    return result


if __name__ == "__main__":
    record("crosstalk",main())
