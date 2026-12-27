"""逐景几何一致性检查。调用方独占已加载的 CSPICE 池，本模块不读文件或修改池。"""
import math

import numpy as np


_R = 1737400.
_FRAME = "MOON_ME_DE421"
# 分别据 reiner_orbit/runtime.py 和 next_orbit/runtime.py 固定的标定。
# CK ID、科学列 [首, 右开端)、有符号列距 mm、焦距 mm、畸变系数 mm^-2、光轴列（一基）。
_OPTICS = {
    "LC": (-85600, (40, 5040), .007, 699.62, 1.81e-5, 2548.),
    "RC": (-85610, (24, 5024), -.007, 701.57, 1.83e-5, 2496.),
}


def _array(values, shape):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("invalid geometry")
    return a


def _lonlat(p):
    x, y, z = p
    return [math.degrees(math.atan2(y, x)) % 360., math.degrees(math.atan2(z, math.hypot(x, y)))]


def _found(result, count):
    # SpiceyPy 可配置为找不到时抛异常，或在末尾返回 found。
    if len(result) == count + 1 and result[-1]:
        return result[:count]
    if len(result) != count:
        raise ValueError("missing geometry")
    return result


def _direction(sp, cam, line, sample, et, bus):
    """科学列中点的局部 ENU。飞行方向按月心惯性速度转入平台系。"""
    def hit(u, v):
        return _array(cam.ray(u, v).intercept(_R), (3,))

    p = hit(sample, line)
    up = p / np.linalg.norm(p)
    east = np.array([-up[1], up[0], 0.])
    east /= np.linalg.norm(east)
    enu = np.column_stack((east, np.cross(up, east), up))
    ds = _array((hit(sample + 1., line) - p) @ enu, (3,))
    dl = _array((hit(sample, line + 1.) - p) @ enu, (3,))
    v_bus = bus @ _array(sp.spkgeo(-85, et, "J2000", 301)[0][3:], (3,))
    v_bus = _array(v_bus / np.linalg.norm(v_bus), (3,))
    obs = _array(cam.pose(line)[0], (3,)) - p
    obs = _array((obs / np.linalg.norm(obs)) @ enu, (3,))
    return dict(mid_lon_lat=_lonlat(p), ds_enu_m=ds.tolist(), dl_enu_m=dl.tolist(),
                mid_observer_unit_enu=obs.tolist(), spacecraft_v_unit_bus=v_bus.tolist(),
                scan="ASCENDING" if dl[1] > 0 else "DESCENDING" if dl[1] < 0 else None,
                flight="+X" if v_bus[0] > 0 else "-X" if v_bus[0] < 0 else None)


def check_optics(sp, cam) -> dict:
    """检查 5×3 个科学像元中心。坐标 [东经度, 月心纬度]，ul/ur/ll/lr 依原始行列。

    比对共用同一时刻、姿轨核及参考系，独立拆解旋转链和求球交。
    不能据此验证绝对指向、行时标定或连续覆盖。缺值拒绝，不写入异常原文。
    """
    out = dict(ok=False, errors=[], body301_radii_km=None, lines=None, samples=None,
               max_rotation_error=None, max_attitude_diff=None, max_orthogonality_error=None,
               max_sincpt_m=None, max_roundtrip_px=None, n_intercepts=0, corners={},
               mid_lon_lat=None, ds_enu_m=None, dl_enu_m=None, mid_observer_unit_enu=None,
               spacecraft_v_unit_bus=None, flight=None, scan=None)
    errors = out["errors"]
    stage = "BODY301_RADII"
    try:
        n, radii = sp.bodvrd("MOON", "RADII", 3)
        radii = _array(radii, (3,))
        out["body301_radii_km"] = radii.tolist()
        if n != 3 or not np.all(radii == _R / 1000.):
            errors.append("BODY301_RADII_not_1737.4_km")
            return out

        stage = "detector"
        side = cam.pid[-2:]
        head_id, span, pitch, f, k, bore = _OPTICS[side]
        if ((cam.id, cam.span, cam.pitch, cam.f, cam.k, cam.bore) != _OPTICS[side]
                or cam.frame != "LRO_LROCNAC" + side[0] or cam.ns != 5064):
            errors.append("detector_calibration_mismatch")
            return out
        first, last = float(span[0]), float(span[1] - 1)
        samples = out["samples"] = [first, (first + last) / 2., last]
        lines = out["lines"] = [i * (cam.nl - 1.) / 4. for i in range(5)]
        attitude, orthogonal, surface, roundtrip = [], [], [], []
        for i, line in enumerate(lines):
            stage = f"pose[{i}]"
            et = cam.et(line)
            ticks = sp.sce2c(-85, et)
            bus, _ = _found(sp.ckgp(-85000, ticks, 0., "J2000"), 2)
            head, _ = _found(sp.ckgp(head_id, ticks, 0., "LRO_SC_BUS"), 2)
            moon = sp.pxform("J2000", _FRAME, et)
            pose = cam.pose(line)[1]
            for rot in (bus, head, moon, pose):
                rot = _array(rot, (3, 3))
                if np.linalg.det(rot) <= 0.:
                    errors.append(stage + "_improper_rotation")
                orthogonal.append(float(np.max(np.abs(rot.T @ rot - np.eye(3)))))
            attitude.append(float(np.max(np.abs(moon @ bus.T @ head.T - pose))))
            for j, sample in enumerate(samples):
                stage = f"intercept[{i},{j}]"
                yd = (sample + 1. - bore) * pitch
                d = np.array([0., yd / (1. + k * yd**2), f])
                hit, _, _ = _found(sp.sincpt("ELLIPSOID", "MOON", et, _FRAME, "NONE",
                                             "-85", cam.frame, d), 3)
                p = _array(1000. * hit, (3,))
                q = _array(cam.ray(sample, line).intercept(_R), (3,))
                surface.append(math.dist(p, q))
                stage = f"project[{i},{j}]"
                uv = _array(cam.project(p), (2,))
                roundtrip.append(math.dist(uv, (sample, line)))
                out["n_intercepts"] += 1
                if i in (0, 4) and j in (0, 2):
                    corner = ("u" if i == 0 else "l") + ("l" if j == 0 else "r")
                    out["corners"][corner] = _lonlat(p)
            if i == 2:
                stage = "direction"
                out.update(_direction(sp, cam, line, samples[1], et, bus))

        out.update(max_attitude_diff=max(attitude), max_orthogonality_error=max(orthogonal),
                   max_rotation_error=max(max(attitude), max(orthogonal)),
                   max_sincpt_m=max(surface), max_roundtrip_px=max(roundtrip))
        for key, threshold in (("max_rotation_error", 1.e-10), ("max_sincpt_m", .0001),
                               ("max_roundtrip_px", .002)):
            if out[key] > threshold:
                errors.append(key)
        out["ok"] = not errors
    except Exception as exc:
        errors.append(f"{stage}:{type(exc).__name__}")
    return out
