"""Independent E011 geometry, exact box sensor, noise and single-draw custodian."""
import argparse
from math import isqrt
import os
from pathlib import Path

from contract11 import (GROUPS, N, EXPERIMENT, code, encode, np, require, sha, pack_input,
                        write_once, resume, published, HERE)

LEVELS = ("pit", "hill", "mid", "weak", "grey", "null", "up", "down")
M = 2048  # projected positions in 1/M metres
X = np.arange(-8,41, dtype=np.int64)
DETECTOR = (np.arange(-1,35)*M-M//2).astype(np.int64)  # 35 boxes incl. both neighbors
NODES = 16*(len(X)-1)


def derive(master, domain):
    require(len(master)==32 and type(domain) is str, "seed contract")
    return sha(b"E011/v1/"+domain.encode("ascii")+b"/"+master)


def projected(h64, sign, d128):
    """Height at integer x, shape [rows,49]. Map every 1/16 m material edge exactly."""
    require(sign in (-1,1) and type(d128) is int and 0 < abs(d128) <= 8, "view")
    require(h64.shape==(N,len(X)) and h64.dtype==np.int64 and
            abs(h64).max() <= 256 and abs(np.diff(h64,axis=1)).max()<=16, "physical class")
    start = M*X + 16*sign*h64 + 16*d128
    step = np.diff(start,axis=1)
    require((step%16==0).all() and step.min()>=1792 and step.max()<=2304, "one-to-one")
    p = np.empty((N, NODES+1), dtype=np.int64)
    p[:,:-1] = (start[:,:-1,None]+(step[:,:,None]//16)*np.arange(16)).reshape(N,-1)
    p[:,-1] = start[:,-1]
    require((p[:,0]<DETECTOR[0]).all() and (p[:,-1]>DETECTOR[-1]).all(), "missing exterior box")
    return p


def exact_boxes(u, c):
    """Integer primitive of a bounded, piecewise constant material. No supersampling."""
    require(c.dtype==np.int64 and c.shape==(N,NODES) and c.min()>=0 and c.max()<=4096, "material")
    widths = np.diff(u, axis=1)
    require((widths > 0).all(), "fold")
    cum = np.pad(np.cumsum(widths*c, axis=1), ((0,0),(1,0)))
    cols = np.stack([np.searchsorted(row, DETECTOR, side="right")-1 for row in u])
    i = np.arange(N)[:,None]
    lengths = DETECTOR-u[i,cols]
    require((lengths >= 0).all() and (lengths<widths[i,cols]).all(), "boundary")
    # The identical partition with unit material must integrate to exactly M per box.
    unit = np.pad(np.cumsum(widths,axis=1), ((0,0),(1,0)))
    require((np.diff(unit[i,cols]+lengths,axis=1)==M).all(), "coverage")
    return np.diff(cum[i,cols]+lengths*c[i,cols],axis=1)


def sensor(h, material, shifts, noise):
    require(noise.dtype==np.int64 and noise.shape==(2,N,N) and abs(noise).max()<=4, "noise")
    boxes = np.stack([exact_boxes(projected(h, s, d),material)
                      for s,d in zip((-1,1),shifts,strict=True)])
    num = boxes[:,:,:-2]+6*boxes[:,:,1:-1]+boxes[:,:,2:]
    den = 8*M
    codes = np.clip((num+noise*M+den//2)//den,0,4096).astype(np.int32)
    require(np.max(abs(codes.astype(np.int64)*den-num))<=den, "noise guarantee")
    return codes, boxes[:,:,1:-1]


def stripes(rng):
    rows = []
    while len(rows) < N:
        flip = int(rng.integers(2))
        lengths = rng.integers(13,84,size=80)
        b = np.repeat((np.arange(80)+flip)%2,lengths)
        phase = int(rng.integers(64))
        row = 2*b[phase:phase+NODES]-1
        rows.extend([row]*int(rng.integers(1,6)))
    return np.asarray(rows[:N], dtype=np.int64)


def generate(master, group):
    seed = int(derive(master, "group/%d"%group),16)
    rng = np.random.Generator(np.random.PCG64(seed))

    def signed(values):
        return int(rng.choice(values))*int(rng.choice([-1,1]))

    shifts = (signed(range(1,9)), signed(range(1,9)))
    x,y = np.meshgrid(X,np.arange(N,dtype=np.int64))
    cx,cy = map(int,rng.integers(14,19,size=2))
    background = signed([8,16])+signed([1,2])*np.clip(x-16,-16,16)+signed([1,2])*(y-16)
    bias = signed([8])
    square = bool(rng.integers(2))
    if square:
        r = np.maximum(abs(x-cx),abs(y-cy))
    else:
        r2 = (x-cx)**2+(y-cy)**2
        r = np.array([isqrt(int(n)) for n in r2.ravel()],dtype=np.int64).reshape(x.shape)
    profile = np.clip(11-r,0,8)
    crop = slice(8,8+N)
    pattern = stripes(rng)
    periodic = 2*((np.arange(NODES)[None,:]+rng.integers(0,64,size=(N,1)))%64<32).astype(np.int64)-1
    noise = rng.integers(-4,5,size=(2,N,N),dtype=np.int64)
    twin = None
    for name in LEVELS:
        if name in ("up","down"):
            sg = 1 if name=="up" else -1
            terrain = np.full_like(x,128*sg)
            initial = np.full_like(x,8)
            material = 2048+sg*1792*periodic
        else:
            sg = 1 if name=="hill" else (0 if name=="null" else -1)
            terrain = background+sg*14*profile
            initial = background+sg*4*profile+(bias if sg else 0)
            material = 2048+{"mid":1280,"weak":512,"grey":0}.get(name,1792)*pattern
        codes, boxes = sensor(terrain,material,shifts,noise)
        target = terrain[:,crop].copy()
        z = initial[:,crop].astype(np.float64)/64.
        sample_id = derive(master, "id/%d/%s"%(group,name))[:32]
        raw = pack_input(codes,z)
        if name=="up":
            twin = (raw, boxes.copy())
        if name=="down":
            require(raw==twin[0] and np.array_equal(boxes,twin[1]), "periodic identity")
        yield (sample_id, raw, name, target, boxes, r[:,crop], shifts, square)


def build(master, base, phase):
    require(phase in ("formal","dev"), "phase")
    lock = code()
    index = {}
    for i in range(GROUPS if phase=="formal" else 1):
        for k, raw, *_ in generate(master,i):
            require(k not in index, "repeated anonymous ID")
            index[k] = resume(base/"inbox"/(k+".bin"),raw)
    ledger = dict(id=EXPERIMENT, code=lock, inputs=index, phase=phase,
                  constructed_nonempty=True, seed_commitment=sha(master))
    return resume(base/"input.json", encode(ledger))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["draw","build","dev","rebuild"])
    parser.add_argument("base", type=Path)
    parser.add_argument("--seed-hex", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    path = args.base/"custody/seed.bin"
    tag = path.with_name("commitment.json")
    lock = code()
    if args.phase == "draw":
        require(not args.base.exists() and not args.seed_hex, "fresh draw only")
        published(args.revision, ())
        seed = os.urandom(32)
        h = write_once(path,seed)
        print("commitment",write_once(tag,encode(dict(id=EXPERIMENT, code=lock,seed_commitment=h))))
        return
    if args.phase=="dev":
        print("dev",build(bytes(range(32)),args.base/"public","dev"))
        return
    if args.phase=="rebuild":
        require(args.seed_hex is not None, "released seed needed")
        seed = bytes.fromhex(args.seed_hex.read_text(encoding="ascii"))
    else:
        require(not args.seed_hex and path.stat().st_size==32, "use original seed")
        seed = path.read_bytes()
        require(tag.read_bytes()==encode(dict(id=EXPERIMENT,code=lock,seed_commitment=sha(seed))),
                "custody chain")
        published(args.revision, (HERE/"commitment.json",))
        require(tag.read_bytes()==(HERE/"commitment.json").read_bytes(), "draw not published")
    print("formal",build(seed,args.base/"public","formal"))


if __name__=="__main__":
    main()
