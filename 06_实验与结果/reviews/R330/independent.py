"""R330 的双目 COLMAP 文本预检。只核对导出的场景内部及约定标定，不读源 DN。"""

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image


W, H = 1281, 385
F = 2073.606492738691
B = 0.30156027102057065
CX, CY = 640.2096481323242 + 0.5, 192.082389831543 + 0.5
PX_TOL = 2e-4


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _rows(path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("#"):
                yield line


def _png(path):
    with Image.open(path) as im:
        _check(im.format == "PNG" and im.size == (W, H) and im.mode == "RGB"
               and im.n_frames == 1 and "transparency" not in im.info, "PNG 格式")
        # PIL 读取 16 位 RGB 时也可能给出 uint8，独立核 IHDR 的位深和颜色类型。
        with path.open("rb") as stream:
            _check(stream.read(26)[24:26] == bytes([8, 2]), "PNG 非 8 位真彩色")
        a = np.asarray(im)
        _check(np.all(a[:, :, 0] == a[:, :, 1]) and np.all(a[:, :, 0] == a[:, :, 2]),
               "PNG 通道灰度不一致")
        return a[:, :, 0].copy()


def _observations(line):
    # 避免同时持有两张图中所有坐标的 Python 数字对象。
    words = (match[0] for match in re.finditer(r"\S+", line))
    for u, v, idx in zip(words, words, words, strict=True):
        x, y = float(u), float(v)
        _check(0.5 <= x <= W - 0.5 and 0.5 <= y <= H - 0.5, "超出像元中心范围")
        yield x, y, int(idx)


def verify(scene: Path) -> dict:
    """固定双眼、米制、1 个 PINHOLE、双轨同序。失败抛异常，成功返回有限汇总。"""
    root = Path(scene)
    sparse = root / "sparse" / "0"
    _check(not any((sparse / (name + ".bin")).exists()
                   for name in ("cameras", "images", "points3D")), "二进制文件可能遮蔽文本")
    camera, = _rows(sparse / "cameras.txt")
    fields = camera.split()
    _check(len(fields) == 8 and fields[:4] == ["1", "PINHOLE", str(W), str(H)],
           "相机型号、编号或分辨率")
    fx, fy, cx, cy = map(float, fields[4:])
    _check(all(abs(x - y) <= 1e-8 for x, y in zip((fx, fy, cx, cy), (F, F, CX, CY))),
           "焦距或主点偏差，检查半像素约定")
    rows = _rows(sparse / "images.txt")
    eyes = {}
    for _ in range(2):
        pose = next(rows, "").split()
        _check(len(pose) == 10 and pose[0] in ("1", "2"), "双目位姿字段")
        idx = int(pose[0])
        name = ("left.png", "right.png")[idx - 1]
        _check(idx not in eyes and pose[8:] == ["1", name], "相机绑定或影像名")
        qw, qx, qy, qz, tx, ty, tz = map(float, pose[1:8])
        _check(all(abs(e) <= 1e-10 for e in (abs(qw) - 1, qx, qy, qz,
                                             tx + (idx - 1) * B, ty, tz)),
               "旋转、平移方向或尺度")
        eyes[idx] = (_png(root / "images" / name), _observations(next(rows, "")))
    _check(next(rows, None) is None, "存在多余视图")
    left, lobs = eyes[1]
    _, robs = eyes[2]
    ids = np.empty(W * H, dtype=np.uint64)
    n = 0
    peak = sum2 = scale = 0.0
    near = math.inf
    far = 0.0
    for record, (u, v, lid), (s, t, rid) in zip(
            _rows(sparse / "points3D.txt"), lobs, robs, strict=True):
        p = record.split()
        _check(len(p) == 12 and n < ids.size, "点字段或点数")
        point = int(p[0])
        _check(0 < point == lid == rid and
               sorted(((int(p[8]), int(p[9])), (int(p[10]), int(p[11])))) == [(1, n), (2, n)],
               "前后向轨迹不一致")
        ids[n] = point
        x, y, z = map(float, p[1:4])
        err = float(p[7])
        _check(all(map(math.isfinite, (x, y, z, err))) and z > 0 and err >= 0 and u > s,
               "非有限值、负误差、非正深度或非正视差")
        i, j = round(u - 0.5), round(v - 0.5)
        _check(abs(u - i - 0.5) <= PX_TOL and abs(v - j - 0.5) <= PX_TOL, "左像素未居中")
        _check(tuple(map(int, p[4:7])) == (int(left[j, i]),) * 3, "稀疏点颜色")
        for dx, a, b in ((x, u, v), (x - B, s, t)):
            e = math.hypot(F * (dx / z) + CX - a, F * (y / z) + CY - b)
            _check(e <= PX_TOL, "重投影误差过大")
            peak, sum2 = max(peak, e), sum2 + e * e
        scale = max(scale, abs(z * (u - s) / (F * B) - 1))
        near, far = min(near, z), max(far, z)
        n += 1
    _check(n > 0 and np.unique(ids[:n]).size == n, "点集为空或 ID 重复")
    _check(scale <= 1e-5, "双目反算尺度误差过大")
    return {
        "points": n, "observations": 2 * n,
        "depth_range_m": [near, far], "max_relative_depth_error": scale,
        "max_reprojection_px": peak, "rms_reprojection_px": math.sqrt(sum2 / (2 * n)),
        "center_minus_principal_px": [W / 2 - cx, H / 2 - cy],
        "existing_ply_unchecked": (sparse / "points3D.ply").exists(),
    }
