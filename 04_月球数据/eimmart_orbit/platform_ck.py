"""Read whole NAIF CK-3 arrays for two epochs. Preserve all time and attitude words."""
from hashlib import sha256
import os
import re
import struct

import numpy as np
import spiceypy as sp

from acquire import BUSES, component, header, kernel_url
from contract import CACHE, PIDS, check


def interval(pid):
    label = (CACHE/(pid+".lbl")).read_text("ascii")
    def clock(tag):
        m = re.search(r'SPACECRAFT_CLOCK_'+tag+r'_COUNT\s*=\s*"1/(\d+):(\d+)"',label)
        return int(m[1])*65536 + int(m[2])
    return clock("START")-131072,clock("STOP")+131072


def extract(s,hashes,version,pid):
    name = BUSES[PIDS.index(pid)].format(version)
    n, rec = header(s,name,hashes)
    endian = {b"BIG-IEEE":">",b"LTL-IEEE":"<"}[rec[88:96]]
    check(struct.unpack_from(endian+"2i",rec,8)==(2,6), "expected DAF CK")
    j,last,free = struct.unpack_from(endian+"3i",rec,76)
    check(free*8<=n+8, "file length")
    used, found, previous = {}, [], 0
    t0,t1 = interval(pid)
    while j:
        check(j not in used and 1<j<=last and j*1024<=n, "bad DAF chain")
        buf = component(s,name,1024*(j-1),1024,n,CACHE/(name+"."+str(j)))
        used[j] = sha256(buf).hexdigest()
        nxt, back, count = struct.unpack_from(endian+"3d",buf)
        # A full 25-slot summary may be followed by an empty terminal summary/name pair.
        empty = j==last and previous>0 and not nxt and count==0 and free==(j+1)*128+1
        check((1<=count<=25 or empty) and int(count)==count and back==previous
              and nxt==int(nxt), "DAF summary")
        for k in range(int(count)):
            a,b,obj,frame,typ,av,lo,hi = struct.unpack_from(endian+"2d6i",buf,24+40*k)
            if obj == -85000 and max(a,t0) <= min(b,t1):
                check(a<=t0<t1<=b and (frame,typ,av)==(1,3,1) and 0<lo<=hi<free, "CK coverage")
                found.append((a,b,lo,hi))
        previous,j = j,int(nxt)
    check(previous==last and len(found)==1, "ambiguous CK segment")
    a,b,lo,hi = found[0]
    start,size = 8*(lo-1), 8*(hi-lo+1)
    check(0<size<=16*1024**2, "array size")
    part = CACHE/(name+".array")
    data = component(s,name,start,size,n,part)
    repeat = component(s,name,start,size,n,CACHE/(name+".repeat"))
    check(data==repeat, "CK remote repeat")
    words = np.frombuffer(data,dtype=endian+"f8").astype(float)
    count = int(words[-1])
    check(words[-1]==count and words[-2]==1 and len(words)==8*count+(count-1)//100+3
          and np.isfinite(words).all(), "expected one CK3 interval")
    times = words[7*count:8*count]
    check(words[-3]==a==times[0] and b==times[-1] and np.all(np.diff(times)>0), "CK times")
    return words, dict(pid=pid,url=kernel_url(name),bytes=n,first_sha256=sha256(rec).hexdigest(),
                       record_sha256=used,range_inclusive=[start,start+size-1],
                       array_sha256=sha256(data).hexdigest(),identical_repeat=True,
                       begin=a,end=b,count=count,max_step_s=float(np.max(np.diff(times)))/65536)


def verify_daf(path, arrays, meta):
    """Compare the entire resulting CK payload, including directories and endpoints."""
    with path.open("rb") as f:
        rec = f.read(1024)
        endian = {b"BIG-IEEE":">",b"LTL-IEEE":"<"}[rec[88:96]]
        j = struct.unpack_from(endian+"i",rec,76)[0]
        f.seek(1024*(j-1))
        desc = f.read(1024)
        check(struct.unpack_from(endian+"3d",desc)==(0.,0.,2.), "output chain")
        for i,(words,m) in enumerate(zip(arrays,meta,strict=True)):
            a,b,*ids,lo,hi = struct.unpack_from(endian+"2d6i",desc,24+40*i)
            check((a,b)==(m["begin"],m["end"]) and ids==[-85000,1,3,1]
                  and hi-lo+1==len(words), "output CK3 descriptor")
            f.seek(8*(lo-1))
            check(f.read(8*len(words))==words.astype(endian+"f8").tobytes(), "output CK3 words")


def assemble(s,hashes,version):
    check(version in ("v01","v02"), "version")
    arrays,meta = zip(*(extract(s,hashes,version,p) for p in PIDS))
    path = CACHE/("e020_"+version+".bc")
    if not path.exists():
        check(s is not None, 'missing assembled file')
        name = os.path.relpath(path)
        check(name.isascii(), "run in worktree root")
        h = sp.ckopn(name,"E020 LRO SC BUS "+version,0)
        try:
            for words,m in zip(arrays,meta,strict=True):
                count = m["count"]
                states = words[:7*count].reshape(count,7)
                sp.ckw03(h,m["begin"],m["end"],-85000,"J2000",True,m["pid"]+" "+version,
                         count,words[7*count:8*count].copy(),states[:,:4].copy(),
                         states[:,4:].copy(),1,[m["begin"]])
        finally:
            sp.ckcls(h)
    verify_daf(path,arrays,meta)
    print("checked",version,[m["count"] for m in meta],flush=True)
    return meta
