"""E014 保管人离线索引。仅依赖 Python 3.12 标准库。

在本目录激活 conda py312 后运行 python -B rebuild.py 逐字节复核。
在无同名产物的副本中加 --create 可首次生成。输入仅限上级目录
4d0dadb 冻结的 spots.csv 和原 GDS 八列投影 raw/points3.xy。
投影没有轨号，沿用原键的轨号并检查 local_id，无法独立重新归轨。
UTC 按字符串，经纬按十进制数精确比较。原表曾以浮点数写出经纬，
因此末尾无效零可不同。flag 和 off 直接复制投影字段，不作位解释、
单位换算或筛选。此表不代表已核对原始质量位或原始离轴角。
"""
import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
SPOTS = "89f226bd9ac83dfa844916dd7b60cb963b553b99b3257b5d1277257369f6e8b3"
XY = "8515a32c149891a0d2d6f79b6f2685baed39dad89309ee5a1b3415d6901abc49"
COUNT = 3148


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, digest, header, count):
    path = HERE.parent / name
    require(path.resolve() == path, "redirected input")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"unrecognized input {name}")
    lines = data.splitlines()
    require(len(lines) == count + 1 and lines[0] == header, f"schema or count {name}")
    return lines[1:], dict(path="../" + name, rows=count, bytes=len(data), sha256=digest)


def rebuild():
    spots, source = pinned("spots.csv", SPOTS, b"window,local_id,clock_key,utc,lon_e,lat_n", COUNT)
    xy, projection = pinned("raw/points3.xy", XY, b"utc,lon,lat,flag,spot,met,sub,off", 100498)
    # Both frozen inputs use unquoted ASCII fields. Keep flag/off as bytes throughout.
    expected = {}
    keys = []
    orbits = set()
    for line in spots:
        _, local, key, utc, lon, lat = line.split(b",")
        orbit, met, tick, slot = map(int, key.split(b"/"))
        local_orbit, _, local_slot = map(int, local.split(b"/"))
        require((orbit, slot) == (local_orbit, local_slot), "clock/local mismatch")
        identity = met, tick, slot
        require(identity not in expected, "ambiguous projected identity")
        expected[identity] = key, utc, Decimal(lon.decode("ascii")), Decimal(lat.decode("ascii"))
        keys.append(key)
        orbits.add(orbit)
    require(len(set(keys)) == COUNT and len(orbits) == 16, "key or orbit count")
    seconds = {k[0] for k in expected}
    found = {}
    for line in xy:
        utc, lon, lat, flag, slot, met, sub, off = line.split(b",")
        if int(met) not in seconds:
            continue
        scaled = Decimal(sub.decode("ascii")) * (1 << 32)
        tick = round(scaled)
        identity = int(met), tick, int(slot)
        if identity not in expected:
            continue
        require(0 <= tick < 1 << 32 and abs(scaled - tick) < Decimal("0.215"), "ambiguous tick")
        key, t, x, y = expected[identity]
        require(key not in found, "duplicate match")
        require(utc == t, "UTC mismatch")
        require(Decimal(lon.decode("ascii")) == x and Decimal(lat.decode("ascii")) == y,
                "coordinate mismatch")
        require(flag and off, "missing projected text")
        found[key] = flag, off
    require(len(found) == COUNT and found.keys() == set(keys), "incomplete join")
    table = b"clock_key,flag,off\n" + b"".join(
        b",".join((key, *found[key])) + b"\n" for key in keys
    )
    rows = [row.split(b",") for row in table.splitlines()[1:]]
    require([row[0] for row in rows] == keys, "order mismatch")
    require(all(tuple(row[1:]) == found[row[0]] for row in rows), "field copy mismatch")
    summary = dict(
        source_commit=BASE,
        inputs=[source, projection],
        match="MET + nearest tick(sub * 2^32) + slot, exact UTC string and exact decimal lon/lat",
        orbit="Inherited from frozen clock_key and checked against local_id. No orbit column in GDS projection.",
        matched_once=len(found), orbits=len(orbits), order="spots.csv",
        key_sha256_lf=sha256(b"".join(k + b"\n" for k in keys)).hexdigest(),
        output=dict(path="clock_flags.csv", rows=len(rows), bytes=len(table),
                    sha256=sha256(table).hexdigest(), fields="clock_key,flag,off"),
        scope="GDS projection text only. No raw instrument checks."
    )
    return table, (json.dumps(summary, indent=2) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="仅在两个输出均不存在时写入")
    args = parser.parse_args()
    table, summary = rebuild()
    files = {HERE / "clock_flags.csv": table, HERE / "summary.json": summary}
    if args.create:
        require(all(not p.exists() and not p.is_symlink() for p in files), "outputs exist")
        for path, body in files.items():
            with path.open("xb") as f:
                f.write(body)
    for path, body in files.items():
        require(path.resolve() == path and path.read_bytes() == body, f"changed {path.name}")
    print("Exact joins:", COUNT, "SHA256:", sha256(table).hexdigest())


if __name__ == "__main__":
    main()
