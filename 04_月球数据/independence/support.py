"""Apollo 11 只读测高与影像支持域审计。没有预测面输入，也不计算高差。"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
SPEC = json.loads((HERE / "split.json").read_text("utf-8"))
for folder in ("altimetry", "orbit", "imagery"):
    sys.path.insert(0, str(DATA / folder))

import lola
import nac
import spiceypy as sp
from fetch_spice import inventory
from pushbroom import SCENES, R0, camera_set, geocentric, verify_labels

IMAGES = ("M150361817", "M150368601", "M1129340193", "M1129347305")
LEFT = tuple(i + "LC" for i in IMAGES)
RIGHT = tuple(i + "RC" for i in IMAGES)
SRC = "https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/20080307/data/"
LALT = "LALT_LGT_TS_20080307"
JAXA = {
    "lbl": (9039, "4bacab5be2f32f86ecdddf5f6503641c3142a614fdb95c24014e4552716417a5"),
    "TAB": (12706470, "f398d1e1e9682352f6e3255de850cf2c5408b91f4310d2e70bd898a75543ace9"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_csv(items):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return out.getvalue()


def get_lalt(ext, local=None):
    """日表服务器可能忽略 Range。只读指定大小，缓存参数也只读。"""
    size, expected = JAXA[ext]
    name = f"{LALT}.{ext}"
    if local is not None:
        buf = (local / name).read_bytes()
    else:
        for suffix in ("?download=1", ""):
            try:
                with requests.get(SRC + name + suffix, stream=True, timeout=(15, 45)) as r:
                    r.raise_for_status()
                    buf = bytearray()
                    for chunk in r.iter_content(65536):
                        buf.extend(chunk)
                        require(len(buf) <= size, "JAXA response exceeds manifest size")
                break
            except requests.RequestException:
                if not suffix:
                    raise
    require(len(buf) == size and hashlib.sha256(buf).hexdigest() == expected, name)
    return bytes(buf)


def in_zone(lon, lat, role, margin=0.):
    west, east, south, north = SPEC[role]
    # 以 1730 km 的较小半径换算保守角距，本区域限于近赤道。
    dy = math.degrees(margin / 1_730_000)
    dx = dy / math.cos(math.radians(1.25))
    return west + dx <= lon < east - dx and south + dy <= lat < north - dy


def track_role(orbit, min_angle):
    if orbit in SPEC["excluded_orbits"]:
        return "nac_excluded"
    if orbit in SPEC["locked_orbits"]:
        return "south_lola"
    if min_angle <= SPEC["offnadir_limit_deg"]:
        return "quarantine"
    for key in ("fit", "debug"):
        if orbit % 2 == SPEC[key + "_parity"]:
            return key
    raise ValueError("invalid parity")


def diameter(source, xyz, spacecraft, range_m):
    """等效横向直径及当地水平切面长轴。未校正局部地形坡度。"""
    delta = spacecraft - xyz
    cosine = (delta @ xyz) / (np.linalg.norm(delta) * np.linalg.norm(xyz))
    require(.75 < cosine <= 1.00000001 and 10_000 < range_m < 200_000, "invalid range/geometry")
    minor = range_m * SPEC["beam_full_rad"][source]
    return minor, float(minor / min(cosine, 1))


def radii(source, major):
    # 对均匀圆盘，任一切向坐标的标准差为 D / 4。
    core = SPEC["psf_cut_sigma"] * major / 4
    guard = SPEC["guard_m"][source]
    result = {"disc": major / 2, "gauss": core, "primary": core + guard}
    if source == "LALT":
        result["stress100"] = core + 100
        result["fwhm50"] = SPEC["psf_cut_sigma"] * major / math.sqrt(8 * math.log(2)) + guard
    return result


def perimeter(xyz, radius):
    """在等半径球上取切面外接正方形的角点、边中点与中心。"""
    up = xyz / np.linalg.norm(xyz)
    east = np.array([-up[1], up[0], 0.])
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    yield xyz
    for x, y in [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        p = xyz + radius * (x * east + y * north)
        yield p * (np.linalg.norm(xyz) / np.linalg.norm(p))


def bounds(projected):
    # 零基像元中心，转为包含所有投影点并留出图像处理余量的整数闭包。
    x, y = zip(*projected)
    pad = SPEC["image_halo_px"]
    return (math.floor(min(x)) - pad, math.floor(min(y)) - pad,
            math.ceil(max(x)) + pad, math.ceil(max(y)) + pad)


def support(camera, img, xyz, radius):
    x0, y0, x1, y1 = bounds(camera.project(p) for p in perimeter(xyz, radius))
    if not (camera.inside(x0, y0) and camera.inside(x1, y1)):
        return "edge"
    # 本批 CDR 的 valid_minimum 由 nac.map_image() 校验。零或负值仍是合法 DN。
    if np.any(img[y0:y1+1, x0:x1+1] < -32752):
        return "invalid_dn"
    return "ok"


def planned_crop(camera, lon, lat, radius):
    # 禁用测高求得的对应像点。输出坐标仅依据预设的三个球高，供取原生像素。
    heights = [SPEC["planning_height_m"], *SPEC["planning_bounds_m"]]
    projected = (camera.project(p) for h in heights
                 for p in perimeter(geocentric(lat, lon, R0 + h), radius))
    x0, y0, x1, y1 = bounds(projected)
    return (max(x0, camera.span[0]), max(y0, 0),
            min(x1+1, camera.span[1]), min(y1+1, camera.nl))


def lalt_records(local):
    label = get_lalt("lbl", local).decode("ascii")
    for key in ("DE421", "Mean Earth/Polar Axis", "1737.4", "163 <BYTES>", "78434", "SLN-L-LALT-4-TOPO-LGT-TS-V2.0"):
        require(key in label, f"LALT label {key}")
    data = get_lalt("TAB", local)
    require(data[:3] == b"#TI" and len(data) == 78435 * 162, "LALT table structure")
    selected = []
    for i in range(1, 78435):
        line = data[i * 162:(i+1) * 162]
        require(line.endswith(b"\r\n"), "LALT row boundary")
        lon, lat = float(line[34:46]), float(line[46:58])
        if not (23.37 <= lon <= 23.51 and .31 <= lat <= 1.24):
            continue
        utc = line[10:34].decode("ascii").strip()
        require(utc.startswith("2008-03-07T12:08:") and in_zone(lon, lat, "west_lalt"), "LALT pass")
        xyz = geocentric(lat, lon, R0 + 1000 * float(line[58:67]))
        sc = np.array([float(line[a:b]) * 1000 for a, b in ((67, 80), (80, 91), (91, 102))])
        rng_m = 1000 * float(line[138:149])
        minor, major = diameter("LALT", xyz, sc, rng_m)
        selected.append((i, utc, lon, lat, xyz, minor, major))
    a, b = SPEC["lalt_table_rows_inclusive"]
    require([x[0] for x in selected] == list(range(a, b+1)), "LALT selection changed")
    return selected


def west(cams, imgs, local):
    samples, crops = [], []
    for n, utc, lon, lat, xyz, minor, major in lalt_records(local):
        row = dict(table_row=n, utc=utc, lon_e=lon, lat_n=lat,
                   minor_m=round(minor, 3), major_m=round(major, 3))
        require(all(cams[k].inside(*cams[k].project(xyz)) for k in LEFT), "LC center changed")
        require(not any(cams[k].inside(*cams[k].project(xyz)) for k in RIGHT), "RC center changed")
        for scenario, radius in radii("LALT", major).items():
            flags = [support(cams[k], imgs[k], xyz, radius) for k in LEFT]
            row[scenario + "_LC_bits"] = "".join("1" if f == "ok" else "0" for f in flags)
            row[scenario + "_geo"] = int(in_zone(lon, lat, "west_lalt", radius))
            row[scenario + "_ok11"] = int(flags[:2] == ["ok", "ok"] and row[scenario + "_geo"])
            row[scenario + "_ok13"] = int(flags[2:] == ["ok", "ok"] and row[scenario + "_geo"])
            if scenario == "primary":
                for k, flag in zip(LEFT, flags):
                    require(radius < 90, "increase fixed planning radius before using this data")
                    x0, y0, x1, y1 = planned_crop(cams[k], lon, lat, 90.)
                    crops.append(dict(table_row=n, product=k, first_sample=x0, first_line=y0,
                                      stop_sample=x1, stop_line=y1, support=flag))
        samples.append(row)
    return samples, crops


def utc_shot(raw, offset):
    sec, sub = struct.unpack_from("<II", raw, offset + 8)
    require(sec != 0xffffffff and sub != 0xffffffff, "missing transmit time")
    return sp.et2utc(sp.unitim(sec + sub / 2**32, "TDT", "ET"), "ISOC", 3)


def decode_track(item, manifest):
    raw = lola.records(None, item)
    pts, _ = lola.decode(item, raw)
    orbit = int(item["orbit"])
    require(len(pts) == int(manifest[orbit]["valid"]), "altimetry table changed")
    if not pts:
        return None, []
    label = (lola.CACHE / (Path(item["stem"]).name + ".lbl")).read_text("ascii")
    created = re.search(r"PRODUCT_CREATION_TIME\s*=\s*([0-9T:-]+)", label).group(1)
    stop = re.search(r"STOP_TIME\s*=\s*([0-9T:.\-]+)", label).group(1)
    spk = re.findall(r'"([^"\n]*?\.bsp)"', label, re.I)
    angle = min(p["offnadir_deg"] for p in pts)
    role = track_role(orbit, angle)
    for p in pts:
        i = (p["record"] - int(item["first_record"])) * 256
        sc_lon, sc_lat, sc_rad = struct.unpack_from("<iiI", raw, i + 24)
        rng_mm = struct.unpack_from("<I", raw, i + 40 * p["spot"] + 12)[0]
        sc = geocentric(sc_lat / 1e7, sc_lon / 1e7, sc_rad / 1e3)
        xyz = geocentric(p["lat_n"], p["lon_e"], p["radius_mm"] / 1e3)
        _, major = diameter("LOLA", xyz, sc, rng_mm / 1e3)
        p.update(xyz=xyz, major=major, utc=utc_shot(raw, i))
        require(item["start_utc"] <= p["utc"] <= stop,
                "transmit time outside product")
    info = dict(orbit=orbit, role=role, raw_spots=len(pts), first_utc=pts[0]["utc"],
                last_utc=pts[-1]["utc"], version=item["version"], rdr_created=created,
                spk="|".join(spk), min_angle_deg=angle,
                min_major_m=round(min(p["major"] for p in pts), 3),
                max_major_m=round(max(p["major"] for p in pts), 3))
    return info, pts


def lola_support(cams, imgs, p, role):
    if role not in ("south_lola", "fit", "debug"):
        return None
    if role == "south_lola" and p["offnadir_deg"] > SPEC["offnadir_limit_deg"]:
        return None
    radius = radii("LOLA", p["major"])["primary"]
    if not in_zone(p["lon_e"], p["lat_n"], role, radius):
        return None
    passing = []
    for suffix, ids in (("LL", LEFT[:2]), ("RR", RIGHT[:2])):
        if all(cams[k].inside(*cams[k].project(p["xyz"])) for k in ids):
            if all(support(cams[k], imgs[k], p["xyz"], radius) == "ok" for k in ids):
                passing.append(suffix)
    return "+".join(passing)


def tracks(cams, imgs, cache):
    lola.CACHE = cache / "altimetry"
    items = rows(DATA / "altimetry/manifest.csv")
    manifest = {int(i["orbit"]): i for i in rows(DATA / "altimetry/windows.csv")}
    require(len(items) == len(manifest) == len({i["orbit"] for i in items}) == 60, "RDR windows")
    summary, ids, seen = [], [], set()
    for item in items:
        info, pts = decode_track(item, manifest)
        if not pts:
            continue
        role = info["role"]
        group = []
        for p in pts:
            key = (p["met_s"], p["met_sub_u32"], p["spot"])
            require(key not in seen, f"duplicate flash/spot in this subset {key}")
            seen.add(key)
            pair = lola_support(cams, imgs, p, role)
            if pair is None:
                continue
            group.append(p)
            p["pair"] = pair
            ids.append((role, p["orbit"], p["record"], p["spot"], pair or "no_pair"))
        kept = [p for p in group if p["pair"]]
        info.update(geo=len(group), ll=sum("LL" in p["pair"] for p in group),
                    rr=sum("RR" in p["pair"] for p in group), passed=len(kept),
                    frames=len({p["record"] for p in kept}),
                    first_key=f'{kept[0]["record"]}/{kept[0]["spot"]}' if kept else "",
                    last_key=f'{kept[-1]["record"]}/{kept[-1]["spot"]}' if kept else "",
                    first_pass_utc=kept[0]["utc"] if kept else "", last_pass_utc=kept[-1]["utc"] if kept else "",
                    min_lon_e=min((p["lon_e"] for p in kept), default=""),
                    max_lon_e=max((p["lon_e"] for p in kept), default=""),
                    min_lat_n=min((p["lat_n"] for p in kept), default=""),
                    max_lat_n=max((p["lat_n"] for p in kept), default=""))
        summary.append(info)
    require({r["orbit"] for r in summary if r["role"] == "south_lola"} == set(SPEC["locked_orbits"]),
            "locked orbit roster changed")
    return summary, ids


def files(cache):
    inventory(cache / "orbit")
    verify_labels(cache / "imagery")
    require({int(s["ORBIT_NUMBER"]) for s in SCENES.values()} == set(SPEC["excluded_orbits"]), "scene roster")
    imgs = {}
    for r in rows(DATA / "imagery/full_stats.csv"):
        name = r["product"]
        path = cache / "imagery" / (name + ".IMG")
        require(lola.digest(path) == r["sha256"], path)
        imgs[name], _ = nac.map_image(path)
    require(set(imgs) == set(LEFT + RIGHT), "CDR images")
    return imgs


def report(samples, summary, ids):
    eligible = [x for x in summary if x["role"] == "south_lola" and x["frames"] >= SPEC["min_frames_per_south_orbit"]]
    west_count = sum(x["primary_ok11"] for x in samples)
    roles = {}
    for name in ("fit", "debug", "south_lola"):
        group = [x for x in summary if x["role"] == name]
        roles[name] = dict(orbits=[x["orbit"] for x in group if x["passed"]],
                           **{k: sum(x[k] for x in group) for k in ("geo", "ll", "rr", "passed", "frames")})
    return dict(spec_sha256=lola.digest(HERE / "split.json"),
                lalt_coverage={k: sum(x[k] for x in samples)
                               for k in samples[0] if k.endswith(("_ok11", "_ok13"))},
                lalt_passes=SPEC["lalt_orbit_passes"],
                west_support_gate=west_count >= SPEC["min_west_spots"],
                lola_total=sum(r["raw_spots"] for r in summary), lola_roles=roles,
                south_support_gate=len(eligible) >= SPEC["min_south_orbits"],
                lola_ids_sha256=hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=DATA.parent / "local")
    cli.add_argument("--jaxa-dir", type=Path, help="离线读取两个 JAXA 文件，否则只在内存中读取公开日表和标签")
    cli.add_argument("--write", action="store_true", help="重建同目录轻量摘要，默认与提交记录比对")
    cli.add_argument("--ids", type=Path, help="可选导出角色、轨号、帧、光斑和可用像对，不覆盖已有文件")
    args = cli.parse_args()
    require(SPEC["fit_parity"] != SPEC["debug_parity"], "duplicate split")
    require(not set(SPEC["excluded_orbits"]) & set(SPEC["locked_orbits"]), "overlapping orbit roles")
    imgs = files(args.cache)
    with camera_set(args.cache / "orbit", "grail") as cams:
        samples, crops = west(cams, imgs, args.jaxa_dir)
        print("LALT west:", sum(r["primary_ok11"] for r in samples), "of", len(samples), flush=True)
        summary, ids = tracks(cams, imgs, args.cache)
    stats = report(samples, summary, ids)
    output = {"lalt.csv": as_csv(samples), "crops.csv": as_csv(crops), "lola_tracks.csv": as_csv(summary),
              "coverage.json": json.dumps(stats, indent=2) + "\n"}
    for name, content in output.items():
        path = HERE / name
        if args.write:
            path.write_text(content, encoding="utf-8", newline="\n")
        else:
            require(path.read_text("utf-8") == content, f"result differs: {name}")
    if args.ids:
        with args.ids.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["role", "orbit", "record", "spot", "pair"])
            writer.writerows(sorted(ids))
    print(output["coverage.json"])


if __name__ == "__main__":
    main()
