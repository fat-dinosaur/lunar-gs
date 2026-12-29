"""隔离当前解释器导入路径。不得改动 E012 的扩展、上游源码或既有环境。"""
import os
from pathlib import Path
import sys
import types

import numpy as np
from scipy.spatial import cKDTree

from common import DGR, GS, PLY, RUNTIME, check_env, need


def meansq(xyz):
    pts = np.asarray(xyz, dtype=np.float64)
    need(pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 4 and np.isfinite(pts).all(), "3-NN")
    dist = cKDTree(pts).query(pts, k=4, eps=0., workers=1)[0][:, 1:]
    return (dist**2).mean(axis=1).astype(np.float32)


def dist_cuda_adapter(t):
    import torch
    return torch.from_numpy(meansq(t.detach().cpu().numpy())).to(t.device)


def bind():
    check_env()
    need("torch" not in sys.modules, "fresh process required")
    sys.path[:0] = [str(k) for k in (RUNTIME, PLY, GS, DGR)]
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    need(torch.__version__ == "2.5.1+cu124" and
         Path(torch.__file__).resolve().is_relative_to(RUNTIME), "E012 torch")
    if os.name == "nt":
        global dll_dir
        dll_dir = os.add_dll_directory(str(RUNTIME/"torch/lib"))
    import diff_gaussian_rasterization as dgr
    import plyfile
    need(Path(dgr._C.__file__).resolve() == DGR/"diff_gaussian_rasterization/_C.pyd"
         and Path(plyfile.__file__).resolve() == PLY/"plyfile.py", "unexpected extension")
    package = types.ModuleType("simple_knn")
    package._C = types.ModuleType("simple_knn._C")
    package._C.distCUDA2 = dist_cuda_adapter
    sys.modules.update({"simple_knn": package, "simple_knn._C": package._C})
    import train
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    need(Path(train.__file__).resolve() == GS/"train.py" and
         not (train.SPARSE_ADAM_AVAILABLE or train.FUSED_SSIM_AVAILABLE or train.TENSORBOARD_FOUND),
         "upstream train or optional dependency changed")
    return train
