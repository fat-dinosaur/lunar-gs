"""R329 · 由校正双目一次生成可训练三轴高斯。单位见 README.md。"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import cv2
import numpy as np

SOURCE = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
F = 2073.606492738691
B = 0.30156027102057065
CX, CY = 640.2096481323242, 192.082389831543
K_FULL = np.array([[F, 0, CX + 326], [0, F, CY + 408], [0, 0, 1]])
CROP = np.s_[408:793, 326:1607]
KEYS = ("left", "right", "valid_left", "valid_right", "K", "baseline_m")
DMIN, DMAX, STEP = 64, 367, 3
# 以下斜率用半像素为单位，平局先选正面。
SLOPES2 = (0, -1, 1, -2, 2)
PX = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25
QY = np.array([1, 4, 6, 4, 1]) / 16
SIGMA_P = np.sqrt(PX @ np.arange(-4, 5)**2)
SIGMA_Q = np.sqrt(QY @ np.arange(-4, 5, 2)**2)
H2 = 1 / 3
SEPARATION = 4
MIN_GRAD, MAX_COST, MIN_GAP = 0.001, 0.04, 0.06


def check_inputs(data):
    for key in KEYS:
        a = data[key]
        if key in ("K", "baseline_m"):
            ref = K_FULL if key == "K" else np.asarray(B)
            if (a.shape != ref.shape or a.dtype != np.float64
                    or not np.allclose(a, ref, rtol=0, atol=1e-12)):
                raise ValueError(f"定标异常 {key}")
        else:
            mask = key.startswith("valid_")
            if a.shape != (1216, 1936) or a.dtype != (np.bool_ if mask else np.uint16):
                raise ValueError(f"尺寸或类型异常 {key}")
            if (not mask and a.max() > 4095) or (mask and not a[CROP].any()):
                raise ValueError(f"DN 或有效域异常 {key}")


def load(path):
    # 核对 E044 的封装文件指纹。仅解包白名单内六个数组。
    with open(path, "rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SOURCE:
            raise ValueError("输入与 E044 的 A_30 指纹不符")
        src.seek(0)
        with np.load(src, allow_pickle=False) as z:
            data = {k: z[k] for k in KEYS}
    check_inputs(data)
    return tuple(np.sqrt(data[k][CROP].astype(np.float32) / 4095)
                 for k in KEYS[:2]) + tuple(data[k][CROP].copy() for k in KEYS[2:4])


def check_pair(left, right, ml, mr):
    if (left.ndim != 2 or left.shape[0] < 9 or left.shape[1] < DMIN + 16
            or left.shape[0] > 385 or left.shape[1] > 1281):
        raise ValueError("训练窗尺寸异常")
    for a, m in ((left, ml), (right, mr)):
        if (a.shape != left.shape or m.shape != a.shape or a.dtype != np.float32
                or m.dtype != np.bool_ or not np.isfinite(a).all()
                or a.min() < 0 or a.max() > 1):
            raise ValueError("灰度或掩膜异常")


def prepare(image, mask, radius):
    # 对所有形状取共用的完整矩形包围盒，含水平差分的 ±1 样点。
    ok = cv2.erode(mask.astype(np.uint8), np.ones((9, 2 * radius + 1), np.uint8),
                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
    dx = np.zeros_like(image)
    dx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) * 0.5
    texture = cv2.blur(np.abs(dx), (9, 9))
    return dx, ok[4:-4:STEP].astype(bool), texture[4:-4:STEP]


def projected_planes(left, right, dl, dr, lo, hi, kernel):
    """固定左坐标，依次对 p 和 ε 积分。相邻视差共用已算的样点。"""
    def along_x(d):
        diff = cv2.absdiff(left[:, d:], right[:, :-d])
        grad = cv2.absdiff(dl[:, d:], dr[:, :-d])
        np.minimum(diff, 0.08, out=diff)
        np.minimum(grad, 0.06, out=grad)
        loss = cv2.addWeighted(diff, 0.5, grad, 1, 0)
        plane = np.zeros_like(left)
        plane[:, d:] = cv2.filter2D(loss, -1, PX[None, :], borderType=cv2.BORDER_CONSTANT)
        return plane

    if kernel == "sheet":
        for d in range(lo, hi + 1):
            yield d, along_x(d)
        return
    prev, cur = along_x(lo - 1), along_x(lo)
    for d in range(lo, hi + 1):
        nxt = along_x(d + 1)
        yield d, cv2.addWeighted(cur, 1 - H2, cv2.add(prev, nxt), H2 / 2, 0)
        prev, cur = cur, nxt


def sweep(left, right, dl, dr, lo, hi, kernel):
    """逐深度生成五个倾斜体核的最小代价与斜率。仅缓存九个视差平面。"""
    planes = {}
    height = left.shape[0]
    for k, plane in projected_planes(left, right, dl, dr, lo - 4, hi + 4, kernel):
        planes[k] = plane
        d = k - 4
        if d < lo:
            continue

        def rows(j, slope2):
            # q=2j，右眼 x=u-d+p-gq-ε，g=slope2/2。
            return planes[d + j * slope2][4 + 2*j:height - 4 + 2*j:STEP]

        center = rows(0, 0)
        best = np.full_like(center, np.inf)
        angle = np.zeros(center.shape, np.int8)
        for g in SLOPES2:
            outer = cv2.add(rows(-2, g), rows(2, g))
            inner = cv2.add(rows(-1, g), rows(1, g))
            cost = cv2.addWeighted(outer, float(QY[0]), inner, float(QY[1]), 0)
            cost = cv2.addWeighted(cost, 1, center, float(QY[2]), 0)
            np.copyto(angle, np.int8(g), where=cost < best)
            np.minimum(cost, best, out=best)
        yield d, best, angle
        del planes[d - 4]


class Competition:
    """逐 d 更新最优和与最终赢家相隔至少 4 px 的最强竞争者。"""
    def __init__(self, shape):
        self.best = np.full(shape, np.inf, np.float32)
        self.alt = self.best.copy()
        self.prefix = [self.best.copy() for _ in range(SEPARATION)]
        self.disp = np.zeros(shape, np.int16)
        self.angle = np.zeros(shape, np.int8)
        self.count = np.zeros(shape, np.int16)

    def update(self, d, cost, angle=None):
        older = self.prefix[d % SEPARATION]
        changed = cost < self.best
        self.count += np.isfinite(cost)
        # 新解出现时，所有可用旧对手恰为前缀 [lo,d−4]。
        np.minimum(self.alt, cost, out=self.alt, where=d - self.disp >= SEPARATION)
        np.copyto(self.alt, older, where=changed)
        np.copyto(self.disp, np.int16(d), where=changed)
        if angle is not None:
            np.copyto(self.angle, angle, where=changed)
        np.minimum(self.best, cost, out=self.best)
        np.copyto(older, self.best)

    def gap(self):
        result = np.zeros_like(self.best)
        ok = np.isfinite(self.alt)
        result[ok] = (self.alt[ok] - self.best[ok]) / (self.alt[ok] + 1e-6)
        return result


def compete(left, right, ml, mr, kernel):
    check_pair(left, right, ml, mr)
    if kernel not in ("solid", "sheet"):
        raise ValueError("未知评分核")
    dl, ok_l, tex_l = prepare(left, ml, 5)
    dr, ok_r, tex_r = prepare(right, mr, 10)
    src = Competition(ok_l.shape)
    dst = Competition(ok_r.shape)
    reverse = np.full(ok_r.shape, np.inf, np.float32)
    for d, cost, angle in sweep(left, right, dl, dr, DMIN,
                                min(DMAX, left.shape[1] - 16), kernel):
        cost[:, :d] = np.inf
        cost[:, d:][~(ok_l[:, d:] & ok_r[:, :-d])] = np.inf
        src.update(d, cost, angle)
        # 对每个右锚点反查所有逐像素左中心。共享同一对能量。
        reverse.fill(np.inf)
        reverse[:, :-d] = cost[:, d:]
        dst.update(d, reverse)
    return src, dst, tex_l, tex_r


def select(src, dst, tex_l, tex_r):
    row, u = np.mgrid[:src.best.shape[0], 5:src.best.shape[1]-5:STEP]
    l = row, u
    d = src.disp[l]
    r = row, u - d
    gap_l, gap_r = src.gap()[l], dst.gap()[r]
    keep = np.ones_like(d, bool)
    info = {"anchors": int(keep.size),
            "tested_depths": int(src.count[l].sum()),
            "single_depth": int((src.count[l] == 1).sum())}
    for why, passed in (
        ("no_support", d > 0),
        ("no_distant_rival", np.isfinite(src.alt[l])),
        ("weak_texture", np.minimum(tex_l[l], tex_r[r]) >= MIN_GRAD),
        ("high_cost", src.best[l] <= MAX_COST),
        ("ambiguous", gap_l >= MIN_GAP),
        ("reverse_conflict", dst.disp[r] == d),
        ("reverse_ambiguous", gap_r >= MIN_GAP),
    ):
        info[why] = int(np.count_nonzero(keep & ~passed))
        keep &= passed
    info["accepted"] = int(keep.sum())
    return {
        "u": u, "v": 4 + STEP * row, "d": d, "slope2": src.angle[l],
        "best": src.best[l], "gap": np.minimum(gap_l, gap_r), "keep": keep,
    }, info


def covariance(u, v, d, slope2):
    """(p,q,ε) → 相机三维扰动的线性映射。三列已乘标准差。"""
    z = F * B / d.astype(np.float64)
    xyz = np.column_stack([(u - CX) * z / F, (v - CY) * z / F, z])
    factors = np.zeros((len(z), 3, 3))
    factors[:, 0, 0] = SIGMA_P * z / F
    factors[:, 1, 1] = SIGMA_Q * z / F
    ray = -xyz / d[:, None]
    factors[:, :, 1] += ray * (slope2[:, None] * (SIGMA_Q / 2))
    factors[:, :, 2] = ray * np.sqrt(H2)
    return xyz, factors @ factors.transpose(0, 2, 1)


def axes(cov):
    var, rot = np.linalg.eigh(cov)
    if np.any(var <= 0):
        raise ValueError("非正定协方差")
    rot = rot[:, :, ::-1].copy()
    for k in (0, 1):
        vec = rot[:, :, k]
        pivot = vec[np.arange(len(vec)), np.abs(vec).argmax(axis=1)]
        vec[pivot < 0] *= -1
    rot[:, :, 2] = np.cross(rot[:, :, 0], rot[:, :, 1])
    # 取 4qqᵀ 中范数最大的列，避开接近 180° 时的小分母。
    a, b, c, d, e, f, g, h, i = rot.reshape(-1, 9).T
    outer = np.stack([
        1+a+e+i, h-f, c-g, d-b,
        h-f, 1+a-e-i, b+d, c+g,
        c-g, b+d, 1-a+e-i, f+h,
        d-b, c+g, f+h, 1-a-e+i,
    ], axis=1).reshape(-1, 4, 4)
    k = outer.diagonal(axis1=1, axis2=2).argmax(axis=1)
    quat = outer[np.arange(len(k)), k]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    quat[quat[:, 0] < 0] *= -1
    return np.sqrt(var[:, ::-1]), quat


def make_field(left, right, picks):
    u, v, d, slope2, gap = (picks[key][picks["keep"]]
                           for key in ("u", "v", "d", "slope2", "gap"))
    xyz, cov = covariance(u, v, d, slope2)
    scale, quat = axes(cov)
    gray = (left[v, u] + right[v, u - d]) * 0.5
    alpha = 0.15 + 0.45 * gap
    field = dict(xyz=xyz, scale=scale, quat=quat, alpha=alpha, gray=gray)
    field = {k: np.ascontiguousarray(a, dtype=np.float32) for k, a in field.items()}
    if (len(u) > 90000 or any(not np.isfinite(a).all() for a in field.values())
            or np.any(field["scale"] <= 0)
            or not np.allclose(np.linalg.norm(field["quat"], axis=1), 1, atol=1e-6, rtol=0)
            or any(np.any((field[k] < 0) | (field[k] > 1)) for k in ("gray", "alpha"))):
        raise ValueError("初场验收失败")
    return field


def initialize(pair, kernel="solid"):
    picks, info = select(*compete(*pair, kernel))
    field = make_field(*pair[:2], picks)
    return field, picks, {"kernel": kernel, **info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("out_npz", type=Path)
    parser.add_argument("--kernel", choices=("solid", "sheet"), default="solid")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.out_npz.suffix.lower() != ".npz" or args.out_npz.exists():
        parser.error("输出须是尚不存在的 .npz 文件")
    field, _, info = initialize(load(args.input_file), args.kernel)
    if not info["accepted"]:
        raise ValueError("无可用射线")
    with args.out_npz.open("xb") as dst:
        np.savez(dst, **field)
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
