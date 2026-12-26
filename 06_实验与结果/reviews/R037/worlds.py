"""Independent public recipe: NumPy PCG64 stream, direct overlap with each box."""
from rebuild import sha, SEED
import numpy as np
from math import isqrt

LABELS = ("pit","hill","mid","weak","grey","null","up","down")
SIDE,PIX=33,1089
ROWS,COLS = np.indices((33,49))
X = COLS-8
CENTRAL = slice(8,-8)
DEN=2048


def tagged(master, label):
    return sha(b"/".join([b"E011",b"v1",label.encode("ascii"),master]))


def stripes(gen):
    bands = []
    while len(bands)<33:
        symbol = 2*int(gen.integers(0,2))-1
        strip = []
        for length in gen.integers(13,84,size=80):
            strip += [symbol]*int(length)
            symbol = -symbol
        off = int(gen.integers(0,64))
        for _ in range(int(gen.integers(1,6))):
            bands.append(strip[off:off+768])
    return np.array(bands[:33],dtype=np.int64)


def overlap(height,material,d,s):
    # Grid is 1/2048 m. At 1/16-m subdivisions, 1024 h is integral.
    a = height[:,:-1,None]
    b = height[:,1:,None]
    j = np.arange(16,dtype=np.int64)
    hz = (a*(16-j)+b*j).reshape(33,768)
    hz = np.column_stack([hz,16*height[:,-1]])
    starts = 128*np.arange(-128,641,dtype=np.int64)+s*hz+16*d+3072
    assert starts[:,0].max()<0 and starts[:,-1].min()>35*DEN
    w = np.diff(starts)
    assert 112<=w.min()<=w.max()<=144
    # Each little strip can touch at most two adjacent boxes. Deposit both
    # intersection lengths separately into 35 bins, without prefix integration.
    u = starts[:,:-1]
    left = u//DEN
    first = np.minimum(w,(left+1)*DEN-u)
    mass = np.zeros((33,35),dtype=np.int64)
    cover = np.zeros_like(mass)
    for ix,ll in ((left,first),(left+1,w-first)):
        rr,cc = np.nonzero((ix>=0)&(ix<35)&(ll>0))
        ids = (rr,ix[rr,cc])
        np.add.at(cover,ids,ll[rr,cc])
        np.add.at(mass,ids,(ll*material)[rr,cc])
    assert np.all(cover==DEN)
    assert 0<=mass.min()<=mass.max()<=DEN*4096
    return mass


def family(master,k):
    gen = np.random.Generator(np.random.PCG64(int(tagged(master,f"group/{k}"),16)))
    def signed(amp):
        return int(gen.choice(amp))*(2*int(gen.integers(2))-1)
    shifts = [signed(list(range(1,9))) for _ in range(2)]
    x0,y0 = map(int,gen.integers(14,19,size=2))
    intercept,dx,dy = signed([8,16]),signed([1,2]),signed([1,2])
    offset = signed([8])
    square = bool(gen.integers(2))
    plane = intercept+dx*(np.maximum(0,np.minimum(X,32))-16)+dy*(ROWS-16)
    dist = np.maximum(abs(X-x0),abs(ROWS-y0)) if square else np.vectorize(
        lambda i,j: isqrt((i-x0)**2+(j-y0)**2),otypes=[np.int64])(X,ROWS)
    size = np.where(dist<3,8,np.maximum(11-dist,0))
    ripples = stripes(gen)
    phases = gen.integers(0,64,size=(33,1))
    repeat = 1-2*((phases+np.arange(768))//32%2)
    errors = gen.integers(-4,5,size=(2,33,33),dtype=np.int64)
    shifts = tuple(shifts)
    for case,shape,contrast in (("pit",-1,1792),("hill",1,1792),("mid",-1,1280),
                                ("weak",-1,512),("grey",-1,0),("null",0,1792),
                                ("up",1,1792),("down",-1,1792)):
        if case in ("up","down"):
            material = 2048+shape*contrast*repeat
            true = np.full_like(plane,128*shape)
            seed_z = np.full_like(plane,8)
        else:
            material = 2048+contrast*ripples
            true = plane+14*shape*size
            seed_z = plane+4*shape*size+(offset if shape!=0 else 0)
        assert abs(true).max()<=256 and np.abs(np.diff(true)).max()<=16
        assert material.min()>=0 and material.max()<=4096
        assert all(1<=abs(v)<=8 for v in shifts)
        boxes = np.asarray([overlap(true,material,d,s) for d,s in zip(shifts,(-1,1))])
        n = np.lib.stride_tricks.sliding_window_view(boxes,3,axis=2)@np.array([1,6,1],np.int64)
        den = 8*DEN
        integer,frac = np.divmod(n+errors*DEN,den)
        raw = integer + (2*frac>=den)
        code = np.maximum(0,np.minimum(4096,raw))
        residual = den*code-n
        assert abs(residual).max()<=den
        stamp = tagged(master,f"id/{k}/{case}")[:32]
        z = seed_z[:,CENTRAL].astype(float)/64
        assert np.max(np.abs(z))<=4
        inputs = code.astype("<i4").tobytes()+z.astype("<f8").tobytes()
        stats = dict(ties=int((frac*2==den).sum()),clipped=int((raw!=code).sum()),
                     minus=int((residual==-den).sum()),plus=int((residual==den).sum()),
                     max_noise=int(abs(residual).max()),max_h64=int(abs(true).max()),
                     max_dh64=int(abs(np.diff(true)).max()))
        params = (x0,y0,intercept,dx,dy,offset)
        yield case,stamp,inputs,z,true[:,CENTRAL],dist[:,CENTRAL],shifts,square,boxes,stats,params


def init_only(z):
    # These two post hoc diagnostics receive z only. Units below are 1/64 m.
    z64 = (64*z).astype(np.int64)
    yy,xx = np.indices(z.shape)
    base = z64[0,0]
    slopes = [int(t)-int(base) for t in (z64[-1,0],z64[0,-1])]
    assert all(t%32==0 for t in slopes)
    ref = base+yy*(slopes[0]//32)+xx*(slopes[1]//32)
    rem = z64-ref
    if not np.any(rem):
        return z.copy(),z.copy(),0
    assert not (rem%4).any()
    center = ref+7*rem//2
    conservative = np.minimum(np.maximum(z64,center-8),center+8)
    possible = [bias for bias in (-8,8) if abs(int(ref[16,16])-bias) in (8,16)]
    assert len(possible) in (1,2)
    exact = center-possible[0] if len(possible)==1 else conservative
    return conservative/64, exact/64,len(possible)
