"""从相机和平台两级 CK 交叉检查姿态，再用 CSPICE 的 SINCPT 复算球面交点。"""
import argparse
import math
from pathlib import Path

import numpy as np
import spiceypy as sp

from fetch_spice import inventory
from pushbroom import CACHE, FRAME, LRRR, R0, camera_set
from recompute import coverage_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    inventory(args.cache)
    angles, distances, roundtrips = [], [], []
    for solution in ("regular", "grail"):
        with camera_set(args.cache, solution) as cams:
            coverage_check(cams)
            if not np.allclose(sp.bodvrd("MOON", "RADII", 3)[1]*1000, R0, rtol=0, atol=1e-6):
                raise ValueError("参考球不匹配")
            for cam in cams.values():
                axis = cam.bore-1
                for line in (0, 12500.125, 26111.5, 39765.25, cam.nl-1):
                    et = cam.et(line)
                    ticks = sp.sce2c(-85, et)
                    b, _ = sp.ckgp(-85000, ticks, 0.0, "J2000")
                    a, _ = sp.ckgp(cam.id, ticks, 0.0, "LRO_SC_BUS")
                    r = sp.pxform("J2000", FRAME, et) @ b.T @ a.T
                    angles.append(float(np.max(np.abs(r-cam.pose(line)[1]))))
                    for sample in (cam.span[0], axis, cam.span[1]-1):
                        # 直接用 IK 已标定的方向和系数复算相机系向量，检查右相机符号和一基转换。
                        if cam.pid.endswith("LC"):
                            focal, pitch, index, k = 699.62, .007, 2548, 1.81e-5
                        else:
                            focal, pitch, index, k = 701.57, -.007, 2496, 1.83e-5
                        y = (sample+1-index)*pitch
                        d = np.array([0., y/(1+k*y*y), focal])
                        p, _, _ = sp.sincpt("ELLIPSOID", "MOON", et, FRAME, "NONE", "-85",
                                            cam.frame, d)
                        actual = cam.ray(sample, line).intercept(R0)
                        distances.append(math.dist(p*1000, actual))
                        roundtrips.append(math.dist(cam.project(p*1000), (sample, line)))
                if cam.inside(*cam.project(LRRR)) != cam.pid.endswith("RC"):
                    raise ValueError(f"左右相机判断异常 {cam.pid}")
    print(f"CK composition, max |matrix difference| {max(angles):.4g}")
    print(f"{len(distances)} intercepts, max |SINCPT - sphere| {max(distances):.5g} m")
    print(f"max |projection - input| {max(roundtrips):.6g} px")
    if max(angles) > 1e-10 or max(distances) > 1e-4 or max(roundtrips) > .002:
        raise ValueError("几何数值交叉检查未通过")


if __name__ == "__main__":
    main()
