"""Independent lattice forward model. Inputs and all clean labels are made here."""
from fixture import F, np
from random import Random
from itertools import pairwise
from bisect import bisect_right

Q,N,P = 4096,33,2048
SEED = 350271
SHIFTS = [i for i in range(-8,9) if i]


def geometry(seed, kind):
    rng = Random(seed)
    # Height units 1/1024. Variation is integral multiples of 1/64 per metre.
    if kind in ("plus","minus","zero","rim","halo"):
        return [dict(plus=4096,minus=-4096,zero=0,rim=128,halo=128)[kind]]*41
    if kind in ("pit","hill"):
        zero = rng.choice((-384,256,144))
        mid = rng.randrange(14,19)
        return [zero+(1 if kind=="hill" else -1)*min(8,max(11-abs(i-mid),0))*256
                for i in range(-4,37)]
    # Include legal heights not representable on the T=256 scan grid.
    arr = [rng.randrange(-1800,1801)]
    for _ in range(40):
        step = 16*rng.choice([-16,16,-1,1,rng.randrange(-16,17)])
        arr.append(arr[-1]+step if abs(arr[-1]+step)<=4096 else arr[-1]-step)
    return arr


def material(seed,kind):
    rng = Random(130000+seed)
    if kind == "flat":
        return [Q//2]*640
    if kind == "halo":
        return [Q*int(-24<=m<-8) for m in range(-64,576)]
    if kind == "noise":
        return [rng.randrange(Q+1) for _ in range(640)]
    if kind == "periodic":
        return [Q*int(i%64 < 32) for i in range(640)]
    v,out = rng.randrange(2), []
    a = 0 if seed%2 else 96
    while len(out)<640:
        out.extend([a if v else Q-a]*rng.randrange(4,67))
        v = 1-v
    return out[:640]


def project(h,sign,d):
    assert len(h)==41 and max(map(abs,h))<=4096 and d in SHIFTS
    ticks = []
    for i,(v,w) in enumerate(pairwise(h)):
        assert abs(w-v)<=256 and (w-v)%16==0
        for k in range(16):
            ticks.append(2048*(i-4)+128*k+sign*(v+k*((w-v)//16))+16*d)
    ticks.append(36*P+sign*h[-1]+16*d)
    assert min(b-a for a,b in pairwise(ticks))>=112
    assert ticks[0]<=-3*1024 and ticks[-1]>=67*1024
    return ticks


def boxes(ticks, colors):
    # Exact intersections on detector ticks. Raw integral in 1/P code.
    sums = [0]*35
    widths = [0]*35
    for (a,b),v in zip(pairwise(ticks),colors,strict=True):
        for j in range(max(-1,(a+1024)//P), min(33,(b+1023)//P)+1):
            overlap = min(b,P*j+1024)-max(a,P*j-1024)
            assert 0 < overlap <= 144
            widths[j+1] += overlap
            sums[j+1] += overlap*v
    assert widths==[P]*35
    return sums


def reference(h,d,sign,colors):
    # Separate path: do not form projected sixteenth nodes on a tick grid.
    # Invert each pixel edge on the original metre-long affine ground section.
    e = [F(i-4)+F(sign*v,2048)+F(d,128) for i,v in enumerate(h)]
    prim = [F()]
    for i,g in enumerate(colors):
        prim.append(prim[-1]+g*(e[i//16+1]-e[i//16])/16)
    def power(x):
        j = bisect_right(e,x)-1
        z = (x-e[j])/(e[j+1]-e[j])
        loc = 16*j+int(16*z)
        return prim[loc]+(16*z-int(16*z))*(prim[loc+1]-prim[loc])
    integrals = [power(F(i,2)) for i in range(-3,68,2)]
    return [(b-a)*P for a,b in pairwise(integrals)]


def line(seed,kind,shift,check=False,profile=None):
    h = geometry(seed,kind) if profile is None else profile
    radiance = material(seed,kind)
    assert all(0<=x<=Q for x in radiance)
    clean, code, eps = [],[],[]
    for k,(sgn,d) in enumerate(zip((-1,1),shift,strict=True)):
        x = boxes(project(h,sgn,d), radiance)
        if check:
            assert reference(h,d,sgn,radiance)==x
        data = []
        for j,(a,b,c) in enumerate(zip(x,x[1:],x[2:])):
            y8 = a+6*b+c
            lower,rest = divmod(y8,8*P)
            delta = (1 if (j+seed+k)%2 else 0 if rest else -1)
            sample = min(Q,max(0,lower+delta))
            if kind == "halo":
                sample = lower
            eps.append(sample*8*P-y8)
            data.append(sample)
        clean.append(x)
        code.append(data)
    assert max(map(abs,eps))<=8*P
    return code,clean,h[4:37],eps


def frame(i, kind, shift):
    signals, raw, truth, noise = [],[],[],[]
    for row in range(N):
        which = ("noise","random","plus","minus","periodic","hill","pit","flat","rim")[row%9] if kind=="mixed" else kind
        c,x,h,e = line(SEED+1000*i+row,which,shift,check=row in (0,1,16,32))
        signals.append(c)
        raw.append(x)
        truth.append(h)
        noise.extend(e)
    codes = np.array(signals,dtype=np.int32).transpose(1,0,2).copy()
    clean = np.array(raw,dtype=np.int64).transpose(1,0,2).copy()
    z = np.array(truth,np.int64)
    # Nonzero initial field with no access to the true query heights.
    yy,xx = np.indices((N,N))
    initial = ((xx-16)*2+(yy-16)+8*((i%3)-1)).astype(np.float64)/64
    return codes,clean,z,initial,noise
