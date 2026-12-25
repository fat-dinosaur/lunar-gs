"""R008 开发区输入。仅从规定的 25 个窗口读取 CDR，不导入原预测或计分代码。"""
import csv
import hashlib
import json
import os
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
SITES = tuple(f"g{i:02d}" for i in range(1, 26))
PIDS = ("M150361817RC", "M150368601RC")
REGISTRY = "eab29d0cad9cef60411ee9e28bd651f140a1839d13b93e07337350b93f21f402"
PROTOCOL = "a3672587531075efbdfd71dfb69055edde95d1449046cbd70f8679f6cf22a33e"


def require(test, detail):
    if not test:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def digest(arr):
    return sha(f"{arr.dtype.str} {arr.shape}\n".encode() + arr.tobytes())


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def axes(row):
    lon, lat = np.deg2rad([float(row["lon_deg"]), float(row["lat_deg"])])
    e = np.array([-np.sin(lon), np.cos(lon), 0.])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    return np.array([e, np.cross(e, up), up])


class Inputs:
    def __init__(self, root):
        self.root = root
        self.cache = root / "local/04_训练输出/E004"
        self.tiles = root / "04_月球数据/tiles"
        protocol = root / "06_实验与结果/protocols/E004.json"
        registry = self.cache / "predictions.json"
        require(file_sha(protocol) == PROTOCOL and file_sha(registry) == REGISTRY, "输入版本已变")
        self.cfg = json.loads(protocol.read_bytes())
        self.seal = json.loads(registry.read_bytes())
        require(tuple(self.cfg["sites"]) == SITES and set(self.seal) == set(SITES), "计划键不符")
        require(tuple(self.cfg["pids"]) == PIDS, "相机不符")
        dev = json.loads((self.tiles / "verification.json").read_bytes())
        files = ["01_基础知识/affine_a11/coefficients.json", "04_月球数据/tiles/centres.csv",
                 "04_月球数据/tiles/plan.json", "04_月球数据/imagery/manifest.csv"]
        for p in files:
            require(file_sha(root / p) == dev["sources"][p], p)
        for name in ("windows.csv", "geometry.csv"):
            require(file_sha(self.tiles / name) == dev["results"][name], name)
        self.hashes = {k: file_sha(root / k) for k in files + [
            "04_月球数据/tiles/windows.csv", "04_月球数据/tiles/geometry.csv",
            "06_实验与结果/protocols/E004_实施.md", "05_算法代码/src/lunargs/fieldstudy.py"]}
        require(json.loads((root / files[2]).read_bytes())["role"] == "development", "非开发区")
        self.centres = table(root / files[1])
        require(tuple(r["id"] for r in self.centres) == SITES, "中心顺序")
        self.windows = {(r["id"], r["pid"]): r for r in table(self.tiles / "windows.csv")}
        self.geometry = {r["id"]: r for r in table(self.tiles / "geometry.csv")}
        self.sensor = {r["product"]: r for r in table(root / files[3]) if r["product"] in PIDS}
        self.anchor = json.loads((root / files[0]).read_bytes())["cameras"]
        self.axes = np.stack([axes(r) for r in self.centres])
        self.radius = float(self.centres[12]["radius_m"])
        require(np.max(np.linalg.norm((self.axes[:, 2]-self.axes[12, 2])*self.radius, axis=1)) < 182,
                "开发区中心越界")
        self.dx = self._east_derivative()

    def _east_derivative(self):
        # 每一行五个中心等间距。解四次插值的导数权重，取沿锚点东向的零面像坐标导数。
        east = np.array([float(r["east_m"]) for r in self.centres]).reshape(5, 5)
        sl = np.array([[[float(self.windows[s, p][k]) for k in ("sample", "line")]
                        for p in PIDS] for s in SITES]).reshape(5, 5, 2, 2)
        grads = []
        for x, positions in zip(east, sl):
            for xi in x:
                w = np.linalg.solve(np.vander((x-xi)/64, increasing=True).T, [0, 1, 0, 0, 0])/64
                grads.append(np.einsum("i,ijk->jk", w, positions))
        return np.stack(grads)

    def read_model(self, site):
        require(site in SITES and self.seal[site]["status"] == "ok", site)
        path = self.cache / "models" / (site+".npz")
        stamp = self.seal[site]
        with np.load(path, allow_pickle=False) as f:
            require(len(f.files) == len(set(f.files)), "重复字段")
            require(str(f["signature"]) == stamp["signature"], "签名不符")
            require(json.loads(str(f["hashes"])) == stamp["hashes"], "内外摘要不符")
            require(set(f.files) == set(stamp["hashes"]) | {"images","times","hashes","signature"},
                    "字段不符")
            a = {k: f[k] for k in (*stamp["hashes"], "images")}
        for k, v in a.items():
            header = (json.dumps([v.shape, v.dtype.str], indent=2)+"\n").encode()
            expected = stamp["images"] if k == "images" else stamp["hashes"][k]
            require(sha(header+v.tobytes()) == expected, f"{site}/{k} 数组散列错误")
        require(a["images"].shape == (2, 64, 64) and np.isfinite(a["images"]).all(), "输入影像")
        bound = self.cfg["stereo"]["max_abs_m"]
        for k in self.cfg["methods"]:
            z = a["raw_"+k].astype(float)
            np.testing.assert_array_equal(a[k], np.where(abs(z) <= bound, z, np.nan))
            require(z.shape == (64, 64), k)
        for k, v, w in (("init", "pyr_init_mean_m", "initial_alpha"),
                        ("refined", "pyr_mean_m", "pyr_opacity"),
                        ("splat", "splat_mean_m", "splat_opacity")):
            np.testing.assert_array_equal(a["raw_"+k], np.where(a[w] >= .5, a[v], np.nan))
        hashes = {k: digest(v) for k, v in a.items()}
        return a, dict(npz=file_sha(path), signature=stamp["signature"], images=hashes["images"],
                       arrays=sha(json.dumps(hashes, sort_keys=True).encode()))

    def native(self, site, i):
        pid = PIDS[i]
        meta = self.sensor[pid]
        wnd = self.windows[site, pid]
        l, t, r, b = (int(wnd[k]) for k in ("left", "top", "right_excl", "bottom_excl"))
        require(0 < l < r < 5064 and 0 < t < b < 52224, "窗口越界")
        with (self.root / "local/imagery" / (pid+".IMG")).open("rb") as f:
            rows = []
            for line in range(t, b):
                f.seek(int(meta["offset_bytes"])+2*(int(meta["samples"])*line+l))
                rows.append(f.read(2*(r-l)))
        data = b"".join(rows)
        require(sha(data) == wnd["sha256"] == self.seal[site]["raw"][i], "原生窗口散列")
        dn = np.frombuffer(data, dtype="<i2").reshape(b-t, r-l)
        require(dn.min() >= int(meta["valid_min"]), "无效像元")
        raw = (dn.astype("f4")*float(meta["scale_iof"])).astype(float)
        origin = np.array([float(wnd["sample"])-l, float(wnd["line"])-t])
        return raw, origin

    def fixed(self):
        mats = np.array([self.anchor[p]["A"] for p in PIDS])
        rays = np.linalg.svd(mats)[2][:, -1]
        xy = rays[:, :2]/rays[:, 2:]
        e = xy[0]-xy[1]
        e /= np.linalg.norm(e)
        f = np.array([-e[1], e[0]])
        angles = np.arctan(xy @ e)
        jac = mats[:, :, :2] @ np.stack([e, f]).T * .6
        jac[:, :, 0] /= np.cos(angles[:, None])
        return np.arctan2(e[1], e[0]), -xy[0]@f, angles, jac

    def calibrate(self, site, images):
        n = SITES.index(site)
        phi0, shear0, angles0, jac0 = self.fixed()
        cams = [warp(*self.native(site, i), images[i], jac0[i]) for i in range(2)]
        geom = self.geometry[site]
        # 第二景为大角视图。用解析边距求其角度，最大方柱半径给出剪切绝对值。
        r = float(geom["radius_m"])
        margin = float(geom["min_target_margin_px"])
        theta2 = -brentq(lambda t: 31.5 - 19.5*np.cos(t)-20*np.sin(t)-margin, .4, .7)
        dist = 18.9/np.cos(theta2)-12*np.tan(theta2)
        shear = -(np.sqrt(r*r - dist*dist)-18.9)/12
        # 对同一组中心，锚点东向单位位移在本地的两个分量经透视压缩后投到原生相机。
        # 整正图的两列雅可比为 g*(A_e/cosθ, A_f)，故逆映射的两个分量为 cosθ·de、df。
        axis = self.axes[n]
        delta = (axis[:2] @ self.axes[12, 0]) * (axis[2] @ self.axes[12, 2])
        uv = np.array([np.linalg.solve(c["jac"], d)*.6 for c, d in zip(cams, self.dx[n])])
        phi = np.arctan2(delta[1], delta[0])-np.arcsin(uv[:, 1].mean()/np.linalg.norm(delta))
        e = np.array([np.cos(phi), np.sin(phi)])
        theta1 = np.arccos(uv[0, 0]/(delta@e))
        angles = np.array([theta1, theta2])
        info = dict(angles_deg=np.rad2deg(angles).tolist(), shear=float(shear), phi=float(phi),
                    dy_disagreement=float(abs(uv[0, 1]-uv[1, 1])),
                    cos2_error=float(uv[1, 0]/(delta@e) - np.cos(theta2)),
                    image_max=[c["max"] for c in cams], centre_px=[c["shift"] for c in cams])
        require(max(info["image_max"]) < 1e-7 and max(info["centre_px"]) < 1e-6
                and abs(info["cos2_error"]) < 1e-7 and info["dy_disagreement"] < 1e-5,
                f"{site} 相机恢复未通过")
        if site == "g13":
            info["anchor_abs"] = dict(phi=abs(phi-phi0), shear=abs(shear-shear0),
                                      angles=np.abs(angles-angles0).tolist(),
                                      jac=float(np.max(abs(np.stack([c["jac"] for c in cams])-jac0))))
            require(max(abs(phi-phi0), abs(shear-shear0), np.max(abs(angles-angles0))) < 1e-6,
                    "g13 锚点检验失败")
        return cams, phi, shear, angles, info


def warp(raw, b, im, start):
    """从不含高程的校正栅格恢复原生重采样映射，以其余像素校验。"""
    row, col = np.indices(im.shape)
    uv = np.stack([col.ravel(), row.ravel()])-31.5
    base = spline_filter(raw, order=3, mode="mirror")

    def interp(j, offset, p):
        return map_coordinates(base, (j@p+offset[:, None])[::-1], order=3,
                               mode="mirror", prefilter=False)

    def scale(x):
        lo, hi = np.quantile(x, [.02, .98])
        return .8/(hi-lo), .1-.8*lo/(hi-lo)

    select = ((row % 2 == 0) & (col % 2 == 0) & (im > 0) & (im < 1)).ravel()
    y = im.ravel()[select].astype(float)
    pts = uv[:, select]
    require(len(y) > 900, "校正像元不足")

    def residual(v):
        x = interp(v[:4].reshape(2, 2), b+v[4:6], pts)
        return v[6]*x+v[7]-y

    initial = np.r_[start.ravel(), 0, 0, scale(interp(start, b, uv))]
    fit = least_squares(residual, initial, method="trf", xtol=1e-13, ftol=1e-13, gtol=1e-12)
    j, offset = fit.x[:4].reshape(2, 2), b+fit.x[4:6]
    result = interp(j, offset, uv)
    gain, bias = scale(result)
    err = np.abs(np.clip(result*gain+bias, 0, 1)-im.ravel())
    return dict(jac=j, b=offset, gain=gain, bias=bias, raw=raw, max=float(err[~select].max()),
                shift=float(np.linalg.norm(offset-b)))
