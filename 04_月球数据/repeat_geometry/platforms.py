"""Acquire only complete CK3 arrays, keyed by kernel AND physical range."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import os
import struct
from xml.etree import ElementTree as ET

import numpy as np
import spiceypy as sp

from pinned import (HERE, CACHE, FILES, DAYS, KERNELS, COMMON, SOURCE,
                    require, archive, digest, save)
from fetch import session, header, piece, full, report


def exposures(day):
    def ticks(clock):
        partition, clock = clock.split("/")
        n, k = map(int, clock.split(":"))
        require(partition == "1" and 0 <= k < 65536, "clock")
        return n*65536+k

    spans = {}
    for pid, row in SOURCE["images"].items():
        if row["day"] != day:
            continue
        root = ET.parse(CACHE/(pid+".xml")).getroot()
        a, b = [ticks(root.findtext(".//{*}spacecraft_clock_"+key+"_count"))
                for key in ("start", "stop")]
        require(a < b, "invalid time order")
        spans[pid] = (a-131072, b+131072)
    require(len(spans) == 2, "two scenes per epoch")
    return spans


def summaries(s, name):
    rec, length = header(s, name)
    order = {b"BIG-IEEE": ">", b"LTL-IEEE": "<"}[rec[88:96]]
    require(rec[:6] == b"DAF/CK" and struct.unpack_from(order+"ii", rec, 8) == (2, 6), "DAF CK")
    j, end, free = struct.unpack_from(order+"3i", rec, 76)
    require(8*(free-1) <= length, "truncated file")
    prev, rows, hashes = 0, [], {}
    while j:
        require(1 < j <= end and 1024*j <= length and str(j) not in hashes, "DAF chain")
        path = piece(s, name, (j-1)*1024, 1024, length)
        data = path.read_bytes()
        hashes[str(j)] = digest(path)
        nxt, back, cnt = struct.unpack_from(order+"3d", data)
        empty = j == end and nxt == cnt == 0 and free == (j+1)*128+1
        require(nxt == int(nxt) and back == prev and cnt == int(cnt)
                and (1 <= cnt <= 25 or empty), "DAF summary")
        for n in range(int(cnt)):
            start, stop, obj, frame, typ, av, lo, hi = struct.unpack_from(order+"2d6i", data, 24+40*n)
            require(start <= stop and 0 < lo <= hi < free, "DAF addresses")
            if obj == -85000:
                rows.append((start, stop, frame, typ, av, lo, hi))
        prev, j = j, int(nxt)
    require(prev == end and rows, "platform CK missing")
    return order, rows, dict(bytes=length, url=FILES[name], first_sha256=sha256(rec).hexdigest(),
                             summary_sha256=hashes)


def payload(s, name, size, order, descriptor):
    a, b, frame, typ, av, lo, hi = descriptor
    offset, nbytes = 8*(lo-1), 8*(hi-lo+1)
    require((frame, typ, av) == (1, 3, 1) and 0 < nbytes <= 16*1024**2, "CK3 format")
    path = piece(s, name, offset, nbytes, size)
    again = piece(s, name, offset, nbytes, size, repeat=True)
    require(digest(path) == digest(again), "repeat mismatch")
    data = np.fromfile(path, dtype=order+"f8").astype(float)
    n = int(data[-1])
    require(n > 1 and n == data[-1] and data[-2] == 1 and np.isfinite(data).all() and
            len(data) == 8*n+(n-1)//100+3, "expected a single CK3 interval")
    times = data[7*n:8*n]
    require(data[-3] == times[0] == a and times[-1] == b and np.all(np.diff(times) > 0),
            "CK interval or ordering")
    return data, dict(inclusive=[offset, offset+nbytes-1], sha256=digest(path), repeat_equal=True,
                      begin=a, end=b, count=n, max_step_s=float(np.diff(times).max()/65536))


def assemble(day, arrays, allow_create):
    """One derived file per date. Verify every double word, including time directories."""
    path = CACHE/("bus_"+day+".bc")
    if not path.exists():
        require(allow_create, "missing "+path.name)
        h = sp.ckopn(os.path.relpath(path), "NAC pair "+day, 0)
        try:
            for i, (data, m) in enumerate(arrays):
                n = m["count"]
                states = data[:7*n].reshape(n, 7)
                sp.ckw03(h, m["begin"], m["end"], -85000, "J2000", True, f"{day}_{i}",
                         n, data[7*n:8*n].copy(), states[:, :4].copy(), states[:, 4:].copy(),
                         1, [m["begin"]])
        finally:
            sp.ckcls(h)
    with path.open("rb") as f:
        h = f.read(1024)
        order = {b"BIG-IEEE": ">", b"LTL-IEEE": "<"}[h[88:96]]
        j = struct.unpack_from(order+"i", h, 76)[0]
        f.seek((j-1)*1024)
        desc = f.read(1024)
        require(struct.unpack_from(order+"3d", desc) == (0., 0., len(arrays)), "rebuilt count")
        for i, (data, m) in enumerate(arrays):
            a, b, *ids, lo, hi = struct.unpack_from(order+"2d6i", desc, 24+40*i)
            require((a, b) == (m["begin"], m["end"]) and ids == [-85000, 1, 3, 1]
                    and hi-lo+1 == len(data), "rebuilt descriptor")
            f.seek(8*(lo-1))
            require(f.read(8*len(data)) == data.astype(order+"f8").tobytes(), "rebuilt data")
    return dict(file=path.name, sha256=digest(path), bytes=path.stat().st_size)


def retrieve(s, day, md5s):
    group = KERNELS[day]
    name = group["lrosc"][0]
    order, rows, audit = summaries(s, name)
    targets = {}
    for pid, (start, stop) in exposures(day).items():
        hits = [r for r in rows if r[0] <= stop and r[1] >= start]
        require(len(hits) == 1 and hits[0][0] <= start < stop <= hits[0][1], "ambiguous "+pid)
        targets.setdefault(hits[0], []).append(pid)
    arrays = []
    for desc, ids in sorted(targets.items()):
        data, details = payload(s, name, audit["bytes"], order, desc)
        arrays.append((data, dict(pids=ids, **details)))
    audit.update(archive_md5_not_verified_for_whole_file=md5s[name], endian=order,
                 arrays=[m for _, m in arrays], local_ck=assemble(day, arrays, s is not None))
    out = {"lrosc": audit}
    for kind in ("lrorg", "lrolc"):
        name = group[kind][0]
        full(s, name, md5s[name])
        out[kind] = dict(url=FILES[name], archive_md5=md5s[name], sha256=digest(CACHE/name),
                         bytes=(CACHE/name).stat().st_size)
    return out


def inventory(download=False):
    md5s = archive()
    result = {"common": {k: dict(url=r["url"], sha256=r["sha256"], bytes=int(r["bytes"]))
                         for k, r in COMMON.items()}, "dates": {}}
    with (session() if download else nullcontext(None)) as s:
        for day in DAYS:
            data = retrieve(s, day, md5s)
            result["dates"][day] = data
            print(day, [m["pids"] for m in data["lrosc"]["arrays"]], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    manifest = inventory(args.download)
    path = HERE/"kernels.json"
    require(path.exists() or args.record, "no manifest")
    save(path, manifest)
    print(report())
