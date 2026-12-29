"""CPU 阶段。隔离 CUDA，实测官方 COLMAP 读取、三邻及官方 PLY 导出。"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
import sys
import json

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge
import field
from common import BASE, SCENE, check_scene, need, sha, write


def fixture(train):
    torch = train.torch
    g = train.GaussianModel(3)
    # 使用 CPU 张量构造仅用于核查格式的人工场。调用原方法 save_ply。
    g._xyz = torch.tensor([[1., 2., 3.], [-1., 4., 5.]])
    g._features_dc = torch.tensor([[[1., 2., 3.]], [[-1., 0., 1.]]])
    g._features_rest = torch.arange(90, dtype=torch.float32).reshape(2, 15, 3)
    g._scaling = torch.log(torch.tensor([[1., 2., 3.], [.25, .05, .01]]))
    g._rotation = torch.tensor([[1., 0., 0., 1.], [1., 0., 0., 0.]])
    g._opacity = torch.tensor([[0.], [-2.]])
    path = BASE/"fixture/NOT_TRAINED.ply"
    g.save_ply(str(path))
    rows = field.read_ply(path)
    xyz, s, r, cov, alpha, sh = field.decode(rows)
    need(np.allclose(cov[0], np.diag([4., 1., 9.])) and np.allclose(r[0, :, 0], [0, 1, 0])
         and np.allclose(s[1], [.25, .05, .01]) and np.array_equal(sh[:, :, 1:].transpose(0, 2, 1),
         g._features_rest.numpy()) and np.array_equal(xyz, g._xyz.numpy()) and
         np.allclose(alpha, [.5, 1/(1+np.exp(2))]), "artificial round trip")
    for section, bad in ((slice(58, 62), 0.), (0, np.nan), (55, -5000.)):
        damaged = rows.copy()
        damaged[0, section] = bad
        try:
            field.decode(damaged)
        except ValueError:
            continue
        raise ValueError("corrupted field accepted")
    return {"points": len(rows), "rejections": 3, "sha256": sha(path)}


def main():
    meta = check_scene()
    train = bridge.bind()
    from scene.dataset_readers import readColmapSceneInfo
    from utils.graphics_utils import fov2focal
    from utils.general_utils import PILtoTorch
    from PIL import Image
    t = train.torch
    need(not t.cuda.is_initialized(), "unexpected CUDA")
    info = readColmapSceneInfo(str(SCENE), "images", "", False, False)
    xyz = info.point_cloud.points
    txt = np.loadtxt(SCENE/"sparse/0/points3D.txt", usecols=(1, 2, 3, 4, 5, 6), ndmin=2)
    need(len(xyz) == meta["geometry"]["points"] and
         np.array_equal(xyz, txt[:, :3].astype(np.float32)) and
         np.array_equal(info.point_cloud.colors, txt[:, 3:]/255.), "initial PLY")
    need(len(info.train_cameras) == 2 and not info.test_cameras, "views")
    for j, cam in enumerate(info.train_cameras):
        need(cam.image_name == ("left.png", "right.png")[j] and not cam.depth_path and
             np.allclose(cam.R, np.eye(3)) and
             np.allclose(cam.T, [-.30156027102057065*j, 0., 0.]) and
             (cam.width, cam.height) == (1281, 385), "camera")
        with Image.open(cam.image_path) as im:
            rgb = PILtoTorch(im, (1281, 385))
            need(rgb.shape == (3, 385, 1281) and
                 np.array_equal(rgb.numpy(), np.asarray(im).transpose(2, 0, 1).astype(np.float32)/255.),
                 "image")
        need(max(abs(fov2focal(fov, n)-2073.606492738691)
                 for fov, n in ((cam.FovX, cam.width), (cam.FovY, cam.height))) < 1e-8, "focal")
    sq = bridge.dist_cuda_adapter(t.from_numpy(xyz.copy())).numpy()
    errors = []
    for i in np.linspace(0, len(xyz)-1, 37, dtype=int):
        brute = ((xyz.astype(float)-xyz[i])**2).sum(axis=1)
        brute[i] = np.inf
        ref = np.float32(np.partition(brute, 2)[:3].mean())
        errors.append(float(abs(sq[i]-ref)))
    need(max(errors) < 1e-8 and (sq > 0).all(), "NN distances")
    report = dict(n=len(xyz), cameras=len(info.train_cameras), radius_m=float(info.nerf_normalization["radius"]),
                  initial_ply=sha(Path(info.ply_path)), initial_knn37_abs_max=max(errors),
                  initial_axis_m=np.quantile(np.maximum(sq, 1e-7)**.5, [0., .5, 1.]).tolist(),
                  torch=str(t.__version__), scipy=scipy.__version__, artificial=fixture(train))
    train.network_gui.listener.close()
    need(not t.cuda.is_initialized(), "GPU used")
    write(BASE/"preflight.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
