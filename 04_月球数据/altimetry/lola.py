"""Apollo 11 逐光斑复查。只读官方缓存，结果默认写入仓库的 local/altimetry/results。"""
import argparse
import csv
import hashlib
import math
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local" / "altimetry"
BASE = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/"
NAC = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO11/"
DTM = "NAC_DTM_APOLLO11_E008N0234.IMG"
CONF = "NAC_DTM_APOLLO11_CONF.IMG"
HASH = {
    DTM: "cfdd25a32cabc3ef6306269a59b7d466c09fbd7b83f6b9dfdb7ee24df78eee44",
    CONF: "463a2e30192b784ff41f12ace7bf6d5985fcdcfb1a66dc65b00f1718ee36ba9c",
}
R = 1737400
NAC_ORBITS = {7293, 7294}


def digest(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def obtain(session, url, path, sha, bounds=None):
    """只在缓存缺失时下载。Range 按字节闭区间；片段与整文件的哈希不可混用。"""
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f"Changed cache file: {path}")
        return
    if session is None:
        raise FileNotFoundError(path)
    headers = {"Accept-Encoding": "identity"}
    if bounds:
        lo, hi, size = bounds
        headers["Range"] = f"bytes={lo}-{hi}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(5):
        try:
            with session.get(url, headers=headers, stream=True, timeout=(15, 90)) as res:
                res.raise_for_status()
                if bounds and (res.status_code != 206 or
                               res.headers.get("Content-Range") != f"bytes {lo}-{hi}/{size}"):
                    raise ValueError(f"Expected exact HTTP range: {url}")
                with tmp.open("wb") as out:
                    for chunk in res.iter_content(262144):
                        out.write(chunk)
            if digest(tmp) != sha:
                raise ValueError(f"SHA-256 mismatch: {url}. Check archive revision.")
            tmp.replace(path)
            return
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(1 + attempt)
        finally:
            tmp.unlink(missing_ok=True)


def records(session, obj):
    stem = obj["stem"]
    path = CACHE / Path(stem).name
    label = path.with_suffix(".lbl")
    obtain(session, BASE + stem + ".lbl", label, obj["label_sha256"])
    fields = dict(re.findall(r'(?m)^\s*([A-Z_]+)\s*=\s*"?([^"\r\n]+)', label.read_text("ascii")))
    expected = {"ORBIT_NUMBER": obj["orbit"], "RECORD_BYTES": "256",
                "COORDINATE_SYSTEM_NAME": "MEAN EARTH/POLAR AXIS OF DE421",
                "START_TIME": obj["start_utc"], "PRODUCT_VERSION_ID": obj["version"],
                "FILE_NAME": path.name.upper() + ".DAT"}
    if any(fields.get(k, "").strip() != v for k, v in expected.items()):
        raise ValueError(f"Label mismatch for {label}")
    first, n = int(obj["first_record"]), int(obj["records"])
    lo = (first - 1) * 256
    dat = path.with_suffix(".dat")
    obtain(session, BASE + stem + ".dat", dat, obj["range_sha256"],
           (lo, lo + n * 256 - 1, 256 * int(fields["FILE_RECORDS"])))
    raw = dat.read_bytes()
    if len(raw) != n * 256:
        raise ValueError(dat)
    return raw


def decode(obj, raw):
    orbit, first = int(obj["orbit"]), int(obj["first_record"])
    points, counts = [], Counter()
    for k in range(0, len(raw), 256):
        met, sub = struct.unpack_from("<II", raw, k)
        angle = struct.unpack_from("<H", raw, k + 240)[0]
        for spot in range(1, 6):
            lon, lat, rad, rng, flag = struct.unpack_from("<iiiI20xI", raw, k + 40 * spot)
            if not (233700000 <= lon <= 235100000 and 3100000 <= lat <= 12400000):
                continue
            counts["inside"] += 1
            if flag & 255:  # 低字节为质量标志。bit 8/9 的 RMU 相位不代表坏点。
                counts["quality"] += 1
                continue
            if rad <= 0 or rng in (0, 0xffffffff) or met == 0xffffffff or angle == 65535:
                counts["missing"] += 1
                continue
            counts["tdc_invalid"] += int(bool(flag & 1024))
            if flag & 1024:
                continue
            points.append(dict(orbit=orbit, record=first + k // 256, spot=spot, met_s=met,
                               met_sub_u32=sub, flag_u32=flag, offnadir_deg=round(math.degrees(angle/20000), 6),
                               lon_e=lon / 1e7, lat_n=lat / 1e7, radius_mm=rad, h_m=(rad-R*1000)/1000))
    return points, counts


def rasters(session, existing):
    # 两个附带 PDS3 标签的 ^IMAGE 记录分别为 2 和 4。
    root = existing or CACHE
    for file, sha in HASH.items():
        obtain(None if existing else session, NAC + file, root / file, sha)
    shape = (13978, 2111)
    return (np.memmap(root / DTM, mode="r", dtype="<f4", offset=8444, shape=shape),
            np.memmap(root / CONF, mode="r", dtype="u1", offset=6333, shape=shape))


def pixel(lon, lat):
    # 以左上像元中心为 (0,0)。CENTER_LATITUDE 是等距圆柱投影的标准纬线。
    scale = R / 2.0000000000006
    x = 2374376.5 + scale * math.radians(lon - 180) * math.cos(math.radians(1))
    y = 18747.5 - scale * math.radians(lat)
    return x, y


def sample(z, q, x, y):
    i, j = math.floor(y), math.floor(x)
    if not (0 <= i < z.shape[0]-1 and 0 <= j < z.shape[1]-1):
        return "edge", None
    if not all(10 <= int(v) <= 14 for v in q[i:i+2, j:j+2].flat):
        return "confidence", None
    a, b, c, d = map(float, z[i:i+2, j:j+2].flat)
    if not all(math.isfinite(v) and abs(v) < 1e5 for v in (a, b, c, d)):
        return "nodata", None
    u, v = x-j, y-i
    return "ok", ((1-u)*a + u*b)*(1-v) + ((1-u)*c + u*d)*v


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(group, points):
    keep = [p for p in points if p["status"] == "ok"]
    diff = np.array([p["dtm_minus_lola_m"] for p in keep])
    counts = Counter(p["status"] for p in points)
    info = dict(group=group, valid_orbits=len({p["orbit"] for p in points}),
                used_orbits=len({p["orbit"] for p in keep}), valid=len(points),
                edge=counts["edge"], confidence=counts["confidence"], nodata=counts["nodata"],
                used=len(keep), frames=len({(p["orbit"], p["record"]) for p in keep}))
    if not keep:
        return info
    info.update(bias_m=diff.mean(), median_m=np.median(diff), mae_m=np.abs(diff).mean(),
                rmse_m=np.sqrt(np.mean(diff**2)), p95_abs_m=np.percentile(np.abs(diff), 95))
    return {k: round(float(v), 4) if isinstance(v, np.floating) else v for k, v in info.items()}


def run(session, existing, gds):
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / "results"
    dst.mkdir(exist_ok=True)
    z, q = rasters(session, existing)
    with (HERE / "manifest.csv").open() as inp:
        manifest = list(csv.DictReader(inp))
    if len({o["orbit"] for o in manifest}) != len(manifest):
        raise ValueError("Duplicate orbit")
    tracks, samples, all_points = [], [], []
    groups = defaultdict(list)
    for obj in manifest:
        pts, c = decode(obj, records(session, obj))
        tracks.append(dict(orbit=obj["orbit"], source=obj["source"], node=obj["node"],
                           file_date=obj["start_utc"][:10], records=obj["records"], inside=c["inside"],
                           rejected_quality=c["quality"], rejected_missing=c["missing"],
                           rejected_tdc=c["tdc_invalid"], valid=len(pts),
                           first=pts[0]["record"] if pts else "", last=pts[-1]["record"] if pts else "",
                           off_min_deg=min((p["offnadir_deg"] for p in pts), default=""),
                           off_max_deg=max((p["offnadir_deg"] for p in pts), default="")))
        if not pts:
            continue
        for p in pts:
            x, y = pixel(p["lon_e"], p["lat_n"])
            status, h = sample(z, q, x, y)
            p.update(col0=round(x, 6), row0=round(y, 6), status=status,
                     dtm_m=round(h, 6) if h is not None else "",
                     dtm_minus_lola_m=round(h-p["h_m"], 6) if h is not None else "")
            groups["same_nac" if p["orbit"] in NAC_ORBITS else "other_orbit"].append(p)
            groups["le_2deg" if p["offnadir_deg"] <= 2 else "gt_2deg"].append(p)
        groups[obj["orbit"]] = pts
        all_points.extend(pts)
        samples.append(pts[len(pts)//2])
    keys = {(p["orbit"], p["record"], p["spot"]) for p in all_points}
    if len(keys) != len(all_points):
        raise ValueError("Duplicate RDR point")
    metrics = [stats("all", all_points)] + [stats(k, groups[k]) for k in
               sorted(groups, key=lambda k: (k.isdigit(), int(k) if k.isdigit() else k))]
    dump(dst / "points.csv", all_points)
    dump(dst / "windows.csv", tracks)
    dump(dst / "examples.csv", samples)
    dump(dst / "metrics.csv", metrics)
    print(metrics[0])
    if gds:
        compare_gds(gds, all_points)


def compare_gds(path, points):
    # MET may restart across the mission. A unique key is checked on this subset only.
    index = {(p["met_s"], p["met_sub_u32"], p["spot"]): p for p in points}
    if len(index) != len(points):
        raise ValueError("Ambiguous MET key")
    seen = set()
    orbits = Counter()
    with path.open() as fh:
        for row in csv.DictReader(fh, skipinitialspace=True):
            k = int(row["Mission_ET"]), round(float(row["Subseconds"])*2**32), int(row["S"])
            p = index[k]
            if k in seen or int(row["Flg"]) or (
                    float(row["Pt_Longitude"]) != p["lon_e"] or
                    float(row["Pt_Latitude"]) != p["lat_n"] or
                    round(float(row["Pt_Radius"])*1e6) != p["radius_mm"]):
                raise ValueError(f"GDS mismatch: {k}")
            seen.add(k)
            orbits[p["orbit"]] += 1
    print("GDS exact matches:", len(seen), dict(sorted(orbits.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="所有输入均来自缓存")
    parser.add_argument("--images", type=Path, help="只读复用另一目录中的两份原始 IMG")
    parser.add_argument("--gds", type=Path, help="可选，对照 ODE GDS 的 *_pts_csv.csv")
    args = parser.parse_args()
    with requests.Session() as s:
        run(None if args.offline else s, args.images, args.gds)
