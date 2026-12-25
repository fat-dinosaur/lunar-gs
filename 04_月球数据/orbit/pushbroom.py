"""Apollo 11 的 8 幅固定 NAC CDR。位置单位 m，方向无量纲，(sample, line) 零基像元中心。"""
from __future__ import annotations

import csv
import hashlib
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import spiceypy as sp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local" / "orbit"
FRAME = "MOON_ME_DE421"
R0 = 1737400.0
# JPL IOM 335-JW,DB,WF-20080314-001 Table 4, ME 坐标，未附加潮汐位移。
LRRR = np.array([1591747.845, 691222.345, 20397.830])
with (HERE / "scenes.csv").open(encoding="utf-8", newline="") as _f:
    SCENES = {row["PRODUCT_ID"]: row for row in csv.DictReader(_f)}


def geocentric(lat_deg: float, lon_e_deg: float, radius_m: float) -> np.ndarray:
    if not (abs(lat_deg) <= 90 and math.isfinite(lon_e_deg) and 0 < radius_m < math.inf):
        raise ValueError("需要月心纬度、东经、正的月心半径 (m)")
    return sp.latrec(radius_m, math.radians(lon_e_deg), math.radians(lat_deg))


def geographic(xyz_m: np.ndarray) -> tuple[float, float, float]:
    radius, lon, lat = sp.reclat(xyz_m)
    return math.degrees(lat), math.degrees(lon) % 360, radius


def verify_labels(folder: Path):
    """逐字节核对 imagery 组获取的独立标签或 IMG 开头的原始标签，排除换景。"""
    for pid, row in SCENES.items():
        path = folder / f"{pid}.IMG"
        if not path.exists():
            path = folder / f"{pid}.lbl"
        with path.open("rb") as f:
            head = f.read(int(row["label_bytes"]))
        if hashlib.sha256(head).hexdigest() != row["label_sha256"]:
            raise ValueError(f"原始标签与 scenes.csv 不符，检查 {path}")


@contextmanager
def camera_set(cache=CACHE, solution="grail"):
    """独占当前进程的 CSPICE 全局池。不混用两种 SPK，避免静默回退。"""
    if solution not in {"grail", "regular"}:
        raise ValueError(solution)
    if sp.ktotal("ALL") != 0:
        raise RuntimeError("SPICE 池已有内核，请新开进程或先卸载")
    with (HERE / "kernels.csv").open(encoding="utf-8", newline="") as f:
        paths = [Path(cache) / row["filename"] for row in csv.DictReader(f)
                 if row["solution"] in ("both", solution)]
    try:
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(path)
            # Windows 版 CSPICE 对非 ASCII 路径处理不稳定，优先用本项目下的相对路径。
            try:
                name = os.path.relpath(path)
            except ValueError:
                name = str(path)
            if os.name == "nt" and not name.isascii():
                raise ValueError("请从项目根目录运行，让内核的相对路径仅含 ASCII 字符")
            sp.furnsh(name)
        yield {pid: NAC(pid) for pid in SCENES}
    finally:
        sp.kclear()


@dataclass(frozen=True)
class Ray:
    center: np.ndarray
    direction: np.ndarray

    def intercept(self, radius_m: float) -> np.ndarray:
        """取光线的第一个正向球面交点。要求观测者在球面之外。"""
        b = float(self.center @ self.direction)
        c = float(self.center @ self.center - radius_m**2)
        disc = b*b - c
        if not (radius_m > 0 and disc >= 0 and b < 0 and c > 0):
            raise ValueError("光线与所给半径无有效近侧交点")
        return self.center + (-b - math.sqrt(disc)) * self.direction


def triangulate(a: Ray, b: Ray) -> tuple[np.ndarray, float, float]:
    """两条异面光线最近点的中点、最短间隔 (m)、夹角 (°)。"""
    u, v = a.direction, b.direction
    if np.linalg.norm(np.cross(u, v)) < 1e-6:
        raise ValueError("两条光线接近平行")
    s, t = np.linalg.lstsq(np.column_stack((u, -v)), b.center - a.center, rcond=None)[0]
    if min(s, t) <= 0:
        raise ValueError("交点在相机后方")
    p, q = a.center + s*u, b.center + t*v
    return (p+q)/2, float(np.linalg.norm(p-q)), math.degrees(sp.vsep(u, v))


class NAC:
    """仅支持表中 v1.9、未做跨轨像素合并、全幅且未翻转的 PDS CDR。"""

    def __init__(self, pid: str):
        meta = SCENES[pid]
        side = pid[-2]
        if (meta["FRAME_ID"] != {"L": "LEFT", "R": "RIGHT"}[side] or
                meta["PRODUCT_VERSION_ID"] != "v1.9" or meta["CROSSTRACK_SUMMING"] != "1"):
            raise ValueError("本模型不覆盖该标签模式")
        self.pid = pid
        self.ns, self.nl = int(meta["LINE_SAMPLES"]), int(meta["LINES"])
        self.frame = "LRO_LROCNAC" + side
        self.id = int(sp.namfrm(self.frame))
        self.span = (40, 5040) if side == "L" else (24, 5024)  # 零基有效列，右端不含

        def ik(key: str, size: int = 1):
            values = sp.gdpool(f"INS{self.id}_{key}", 0, size)
            return float(values[0]) if size == 1 else values

        self.f = ik("FOCAL_LENGTH")
        self.bore = ik("BORESIGHT_SAMPLE")
        self.k = ik("OD_K")
        # 扫描线位于 detector line 0，零基 sample 要先加 1 再减光轴列。
        self.pitch = float(ik("TRANSY", 3)[1])
        if (ik("PIXEL_SAMPLES") != self.ns or ik("BORESIGHT_LINE") != 0 or
                not np.allclose(ik("TRANSX", 3)[:2], 0) or ik("TRANSY", 3)[0] != 0 or
                abs(self.pitch) != ik("PIXEL_PITCH")):
            raise ValueError("IK 焦平面不符合本批线阵假设")
        duration, unit = meta["LINE_EXPOSURE_DURATION"].split()
        if unit != "<ms>":
            raise ValueError(unit)
        self.period = (float(duration) * 1e-3 * (1 + ik("MULTIPLI_LINE_ERROR"))
                       + ik("ADDITIVE_LINE_ERROR"))
        self.preroll = sp.scs2e(-85, meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"])
        self.et0 = (self.preroll + ik("CONSTANT_TIME_OFFSET")
                    + (ik("ADDITIONAL_PREROLL") + 0.5) * self.period)

    def et(self, line: float) -> float:
        if not -0.5 <= line <= self.nl - 0.5:
            raise ValueError("行号超出范围")
        return self.et0 + line*self.period

    def pose(self, line: float) -> tuple[np.ndarray, np.ndarray]:
        """返回航天器月心位置 m 和从相机系到月固系的旋转。"""
        et = self.et(line)
        position_km, _ = sp.spkpos("-85", et, FRAME, "NONE", "MOON")
        return position_km*1000, sp.pxform(self.frame, FRAME, et)

    def inside(self, sample: float, line: float) -> bool:
        """仅检测科学成像列和影像边界，实际 DN 仍须另验。"""
        return (self.span[0]-0.5 <= sample < self.span[1]-0.5
                and -0.5 <= line < self.nl-0.5)

    def ray(self, sample: float, line: float) -> Ray:
        if not self.inside(sample, line):
            raise ValueError(f"{self.pid} 无效行列 ({sample}, {line})")
        c, r = self.pose(line)
        yd = self.pitch*(sample + 1 - self.bore)
        yc = yd/(1 + self.k*yd*yd)
        return Ray(c, r @ np.array([0., yc, self.f])/math.hypot(yc, self.f))

    def project(self, xyz_m: np.ndarray) -> tuple[float, float]:
        """局部反投影。地物须在扫描行区间内，越出样本范围会返回外推值，调用方检查 inside。"""
        def in_camera(line):
            center, rotation = self.pose(line)
            return rotation.T @ (xyz_m-center)

        # 只对本地单次过境单根问题适用，沿扫描方向的焦平面坐标 x = 0。
        line = brentq(lambda l: in_camera(l)[0], -0.5, self.nl-0.5, xtol=1e-6)
        _, y, z = in_camera(line)
        if not z > 0:
            raise ValueError("目标在相机背面")
        yu = self.f*y/z
        disc = 1 - 4*self.k*yu*yu
        if disc < 0:
            raise ValueError("超出近轴畸变可逆范围")
        yd = 2*yu/(1 + math.sqrt(disc))
        return float(yd/self.pitch + self.bore - 1), float(line)
