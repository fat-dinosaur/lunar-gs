"""A_30 图像到标定 COLMAP 文本，既不加载原有视差也不加载任何评价字段。"""
import io
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import independent
from common import BASE, ROOT, SCENE, SOURCE, need, sha, write

CROP = np.s_[408:793, 326:1607]
STEP = 6


def put(name, raw):
    file = SCENE/name
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        need(file.read_bytes() == raw, name+" changed")
    else:
        with file.open("xb") as f:
            f.write(raw)


def points(left, right, vl, vr):
    # E042 基线参数，独立执行。OpenCV 先处理完整校正图。
    stereo = cv.StereoSGBM_create(minDisparity=64, numDisparities=304, blockSize=5,
                                 P1=200, P2=800, disp12MaxDiff=1, preFilterCap=31,
                                 uniquenessRatio=10, speckleWindowSize=100,
                                 speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
    disparity = stereo.compute(left, right)[CROP].astype(float)/16
    v, u = np.mgrid[3:385:STEP, 3:1281:STEP].reshape(2, -1)
    d = disparity[v, u]
    r = u-d
    keep = (d >= 64) & (r >= 0) & (r <= 1280) & vl[CROP][v, u]
    keep &= vr[CROP][v, np.clip(np.floor(r+.5).astype(int), 0, 1280)]
    return u[keep], v[keep], d[keep]


def main():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    rec = ROOT / "06_实验与结果/records/E044/predictions.json"
    identity = json.loads(rec.read_bytes())["views"]["A_30"]["input_sha256"]
    need(sha(SOURCE) == identity, "A_30")
    with np.load(SOURCE, allow_pickle=False) as z:
        k, b = z["K"].astype(float), float(z["baseline_m"].item())
        vl, vr = (z["valid_"+eye].astype(bool) for eye in ("left", "right"))
        pair = []
        errors = []
        for eye, valid in (("left", vl), ("right", vr)):
            im = z[eye]
            need(im.shape == valid.shape == (1216, 1936) and im.dtype == np.uint16
                 and im.max() <= 4095 and valid[CROP].all(), "DN, size or invalid crop")
            intens = np.sqrt(im.astype(np.float32)/4095.)
            gray = np.rint(255*intens).astype(np.uint8)
            pair.append(gray)
            png = io.BytesIO()
            Image.fromarray(gray[CROP]).convert("RGB").save(png, format="PNG")
            put("images/"+eye+".png", png.getvalue())
            errors.append(float(abs(gray[CROP].astype(float)/255 -
                                    np.sqrt(im[CROP].astype(float)/4095)).max()))
    f, cx, cy = k[0, 0], k[0, 2]-326, k[1, 2]-408
    need(abs(b-.30156027102057065) < 1e-12 and
         np.allclose(k, [[2073.606492738691, 0, 966.2096481323242],
                        [0, 2073.606492738691, 600.082389831543], [0, 0, 1]], atol=1e-9, rtol=0), "rig")
    u, v, d = points(*pair, vl, vr)
    z = f*b/d
    x, y = (u-cx)*z/f, (v-cy)*z/f
    rgb = pair[0][CROP][v, u]
    folder = "sparse/0/"
    put(folder+"cameras.txt", f"1 PINHOLE 1281 385 {f} {f} {cx+.5} {cy+.5}\n".encode())
    lines = []
    for i, name, tx, col in ((1, "left", 0., u), (2, "right", -b, u-d)):
        lines.append(f"{i} 1 0 0 0 {tx} 0 0 1 {name}.png\n")
        lines.append(" ".join(f"{a+.5} {h+.5} {j+1}"
                              for j, (a, h) in enumerate(zip(col, v, strict=True)))+"\n")
    put(folder+"images.txt", "".join(lines).encode())
    # 模型精确按给定 d 和标定反投影。0 为自身几何一致误差，非测量噪声。
    rows = (f"{j+1} {xx:.17g} {yy:.17g} {zz:.17g} {c} {c} {c} 0 1 {j} 2 {j}\n"
            for j, (xx, yy, zz, c) in enumerate(zip(x, y, z, rgb, strict=True)))
    put(folder+"points3D.txt", "".join(rows).encode())
    test = independent.verify(SCENE)
    test.pop("existing_ply_unchecked")
    need(len(u) == test["points"] and len(u) > 4, "tracks")
    files = {p.relative_to(SCENE).as_posix(): sha(p) for p in sorted(SCENE.rglob("*"))
             if p.suffix in (".txt", ".png")}
    need(len(files) == 5, "extra files")
    report = dict(source=identity, files=files, cv=cv.__version__, numpy=np.__version__,
                  stride=STEP, quantization_max=errors, geometry=test)
    write(BASE/"scene.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
