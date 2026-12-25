"""逐景、同名点、跨年留出视角与 DTM 的诊断。所有输出在本机，选取小文件入库。"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import spiceypy as sp

from fetch_spice import inventory
from pushbroom import (CACHE, HERE, FRAME, LRRR, R0, SCENES, camera_set,
                       geocentric, geographic, triangulate, verify_labels)

RIGHT = [pid for pid in SCENES if pid.endswith("RC")]
LM = geocentric(0.67416, 23.47314, 1735472.732)  # 仅借用 LRRR 的月心半径
DTM = "NAC_DTM_APOLLO11_E008N0234.IMG"
CONF = "NAC_DTM_APOLLO11_CONF.IMG"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(val, 8) if isinstance(val, float) else val
                             for key, val in row.items()})


class Terrain:
    """只支持已核对的 PDS3 产品版本。仅在四邻像元都可信时插值，含人工编辑的窗口剔除。"""
    def __init__(self, root):
        self.sha256 = {name: digest(root/name) for name in (DTM, CONF)}
        if self.sha256 != {
            DTM: "cfdd25a32cabc3ef6306269a59b7d466c09fbd7b83f6b9dfdb7ee24df78eee44",
            CONF: "463a2e30192b784ff41f12ace7bf6d5985fcdcfb1a66dc65b00f1718ee36ba9c",
        }:
            raise ValueError("Apollo 11 的 DTM 或 CONF 不是已验证版本")
        # ^IMAGE 记录号分别是 2 和 4，RECORD_BYTES 分别是 8444 和 2111。
        shape = (13978, 2111)
        self.z = np.memmap(root/DTM, dtype="<f4", mode="r", offset=8444, shape=shape)
        self.q = np.memmap(root/CONF, dtype="u1", mode="r", offset=6333, shape=shape)

    def height(self, lat, lon):
        scale = R0 / 2.0000000000006
        x = 2374376.5 + scale*math.radians(lon-180)*math.cos(math.radians(1))
        y = 18747.5 - scale*math.radians(lat)
        row, col = math.floor(y), math.floor(x)
        if not (0 <= row < self.z.shape[0]-1 and 0 <= col < self.z.shape[1]-1):
            return None
        z = self.z[row:row+2, col:col+2]
        q = self.q[row:row+2, col:col+2]
        if not np.all((q >= 10) & (q <= 14) & np.isfinite(z) & (np.abs(z) < 1e30)):
            return None
        dy, dx = y-row, x-col
        return float(np.array([1-dy, dy]) @ z @ np.array([1-dx, dx]))


def coverage_check(cameras):
    """每个视图从首行前缘到末行后缘均需落在有效姿态插值区间和位置覆盖内。"""
    bounds = {}
    for kind in ("CK", "SPK"):
        for k in range(sp.ktotal(kind)):
            name = sp.kdata(k, kind)[0]
            for obj in (sp.ckobj(name) if kind == "CK" else sp.spkobj(name)):
                if obj not in (-85, -85000, -85610, -85600):
                    continue
                win = (sp.ckcov(name, obj, False, "INTERVAL", 0, "TDB")
                       if kind == "CK" else sp.spkcov(name, obj))
                for pid, cam in cameras.items():
                    if obj in (-85, -85000, cam.id) and sp.wnincd(cam.et(-0.5), cam.et(cam.nl-0.5), win):
                        bounds.setdefault(pid, {})[str(obj)] = Path(name).name
    for pid, cam in cameras.items():
        if set(bounds.get(pid, {})) != {"-85", "-85000", str(cam.id)}:
            raise ValueError(f"{pid} 轨迹或姿态有覆盖缺口")
    return bounds


def scene_row(cam):
    meta = SCENES[cam.pid]
    start, stop = cam.et(0), cam.et(cam.nl-1)
    start_err = (start-sp.str2et(meta["START_TIME"]))*1000
    stop_err = (stop-sp.str2et(meta["STOP_TIME"]))*1000
    if max(abs(start_err), abs(stop_err)) > 0.6:
        raise ValueError("行时与标签不一致")
    radius = geographic(LRRR)[2]
    s, l = cam.project(LRRR)
    sm, lm = cam.project(LM)
    valid = cam.inside(s, l)
    if valid != cam.pid.endswith("RC"):
        raise ValueError("反射器的画幅归属改变")
    # 仅用给定半径的球，像素 -> 球面 -> 像素。包含首末行、左右科学列两端。
    errors = []
    for i in (cam.span[0], cam.ns/2-0.5, cam.span[1]-1):
        for j in (0, cam.nl/2-0.5, cam.nl-1):
            xyz = cam.ray(i, j).intercept(radius)
            errors.append(math.dist(cam.project(xyz), (i, j)))
    if max(errors) > 0.002:
        raise ValueError(f"往返误差过大 {cam.pid}")
    center = cam.ray(cam.ns/2-0.5, cam.nl/2-0.5).intercept(radius)
    clat, clon, _ = geographic(center)
    def ground(i, j):
        return cam.ray(i, j).intercept(radius)

    midline = (cam.nl-1)/2
    pos, rotation = cam.pose(midline)
    # 无坡度球面、几何太阳方向，不加光行时修正。只与公开中心角度作量级对照。
    sun, _ = sp.spkpos("SUN", cam.et(midline), FRAME, "NONE", "MOON")
    to_sun, to_lro = sun*1000-center, pos-center
    incidence = math.degrees(sp.vsep(center, to_sun))
    emission = math.degrees(sp.vsep(center, to_lro))
    phase = math.degrees(sp.vsep(to_sun, to_lro))
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10):
        raise ValueError("姿态旋转矩阵异常")
    return dict(product=cam.pid, et_first_s=start, period_us=cam.period*1e6,
                first_utc=sp.et2utc(start, "ISOC", 6), last_utc=sp.et2utc(stop, "ISOC", 6),
                first_minus_label_ms=start_err, last_minus_label_ms=stop_err,
                sc_mid_x_m=pos[0], sc_mid_y_m=pos[1], sc_mid_z_m=pos[2],
                center_lat_deg=clat, center_lon_e_deg=clon,
                incidence_deg=incidence, emission_deg=emission, phase_deg=phase,
                lrrr_in_frame=int(valid), lrrr_sample=s if valid else None, lrrr_line=l if valid else None,
                lm_sample=sm if cam.inside(sm, lm) else None, lm_line=lm if cam.inside(sm, lm) else None,
                lrrr_across_m=math.dist(ground(s+1, l), ground(s, l)) if valid else None,
                lrrr_along_m=math.dist(ground(s, l+1), ground(s, l)) if valid else None,
                roundtrip_max_px=max(errors))


def intersect(cameras, rows, terrain):
    points = []
    for n, row in enumerate(rows, 1):
        a, b = cameras[row["view1"]], cameras[row["view2"]]
        uv = tuple(float(row[k]) for k in ("sample1", "line1"))
        vw = tuple(float(row[k]) for k in ("sample2", "line2"))
        xyz, gap, theta = triangulate(a.ray(*uv), b.ray(*vw))
        lat, lon, r = geographic(xyz)
        z = terrain.height(lat, lon) if terrain else None
        points.append(dict(tie_id=n, view1=a.pid, view2=b.pid, lat_deg=lat, lon_e_deg=lon,
                           height_m=r-R0, angle_deg=theta, gap_m=gap,
                           reproj1_px=math.dist(a.project(xyz), uv),
                           reproj2_px=math.dist(b.project(xyz), vw),
                           dtm_m=z, minus_dtm_m=None if z is None else r-R0-z))
    return points


def held_out(cameras, tracks):
    """只用两幅 2011 RC 三角交会，按各自真实行时预测 2013 RC 的 sample 和 line。"""
    rows = []
    for row in tracks:
        uv = {p: (float(row[p+"_sample"]), float(row[p+"_line"])) for p in RIGHT}
        xyz, gap, _ = triangulate(*(cameras[p].ray(*uv[p]) for p in RIGHT[:2]))
        for p in RIGHT[2:]:
            predicted = cameras[p].project(xyz)
            if not cameras[p].inside(*predicted):
                raise ValueError("预测越出保留视角")
            ds, dl = np.subtract(uv[p], predicted)
            rows.append(dict(track_id=int(row["track_id"]), edges=int(row["edges"]), target=p,
                             gap2011_m=gap, obs_minus_pred_s_px=ds, obs_minus_pred_l_px=dl,
                             error_px=math.hypot(ds, dl)))
    return rows


def q(values):
    """按顺序返回 10%、50%、90% 分位，线性插值。"""
    return np.round(np.percentile(values, (10, 50, 90)), 6).tolist() if values else []


def summary(cameras, pairs, transfers):
    results = {"pairs": [], "cross_year": [], "lrrr": []}
    for a, b in (RIGHT[:2], RIGHT[2:]):
        r1, r2 = [cameras[p].ray(*cameras[p].project(LRRR)) for p in (a, b)]
        point, gap, theta = triangulate(r1, r2)
        if math.dist(point, LRRR) > 0.005:
            raise ValueError("反射器投影闭环失败")
        results["lrrr"].append(dict(views=[a, b], baseline_m=round(math.dist(r1.center, r2.center), 5),
                                    convergence_deg=round(theta, 6),
                                    synthetic_closure_m=round(math.dist(point, LRRR), 7)))
    grouped = defaultdict(list)
    for item in pairs:
        grouped[item["view1"], item["view2"]].append(item)
    for views, pts in grouped.items():
        record = dict(views=views, n=len(pts))
        for field in ("angle_deg", "gap_m", "reproj1_px", "reproj2_px", "height_m", "minus_dtm_m"):
            record[field] = q([p[field] for p in pts if p[field] is not None])
        record["n_dtm"] = sum(p["minus_dtm_m"] is not None for p in pts)
        results["pairs"].append(record)
    for pid in RIGHT[2:]:
        for edges in (0, 6):
            selected = [p for p in transfers if p["target"] == pid and p["edges"] >= edges]
            results["cross_year"].append(dict(target=pid, min_edges=edges, n=len(selected),
                                              ds_px=q([p["obs_minus_pred_s_px"] for p in selected]),
                                              dl_px=q([p["obs_minus_pred_l_px"] for p in selected]),
                                              error_px=q([p["error_px"] for p in selected])))
    return results


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    inventory(args.cache)
    if args.labels:
        verify_labels(args.labels)
    terrain = Terrain(args.terrain) if args.terrain else None
    ties, tracks = args.imagery/"tie_points.csv", args.imagery/"joint_tracks.csv"
    rows, transfers = read_csv(ties), read_csv(tracks)
    report = dict(frame=FRAME, radius_ref_m=R0, lrrr_me_m=LRRR.tolist(),
                  kernels_sha256=digest(HERE/"kernels.csv"), labels_sha256=digest(HERE/"scenes.csv"),
                  quantiles=[0.1, 0.5, 0.9], tie_sha256=digest(ties), track_sha256=digest(tracks),
                  dtm_sha256=terrain.sha256 if terrain else None, spiceypy=sp.__version__,
                  cspice=sp.tkvrsn("TOOLKIT"))
    for solution in ("regular", "grail"):
        with camera_set(args.cache, solution) as cameras:
            coverage = coverage_check(cameras)
            scenes = [scene_row(cam) for cam in cameras.values()]
            points = intersect(cameras, rows, terrain)
            checks = held_out(cameras, transfers)
            for label, data in (("scenes", scenes), ("points", points), ("cross_year", checks)):
                write_csv(args.out / f"{solution}_{label}.csv", data)
            report[solution] = summary(cameras, points, checks)
            report[solution]["coverage"] = coverage
    (args.out/"geometry.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE, help="内核目录")
    parser.add_argument("--imagery", type=Path, default=HERE.parent/"imagery", help="同名点目录")
    parser.add_argument("--labels", type=Path, help="可选。核对 8 景 IMG 或原始标签")
    parser.add_argument("--terrain", type=Path, help="可选。Apollo 11 DTM 与 CONF 两个 IMG 所在目录")
    parser.add_argument("--out", type=Path, default=CACHE/"results")
    run(parser.parse_args())
