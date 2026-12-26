"""仅复核 3 次 CPU 拟合。原阵列只在本审查目录临时保存，主仓只读。"""
import os
import sys
from pathlib import Path
import hashlib
import json

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE / "r004_replay.npz"
JOBS = [(1049, 4, 16), (1049, 4, 32), (1193, 16, 16)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def paths(repo):
    base = Path(repo).resolve()
    mod = base / "05_算法代码/src/lunargs"
    exp = base / "06_实验与结果"
    sup = base / "02_高斯泼溅学习/support_bound"
    rec = exp / "records/E001"
    man = read_json(rec / "manifest.json")
    if digest(sup/"controlled.csv") != "a384ff8e1c6692582e844f9acc935d3bdbb2938646f9b6eb8b5f3d89e0bd200b":
        raise ValueError("controlled.csv has changed since d805272")
    for k, v in man["inputs"].items():
        if digest(base/k) != v:
            raise ValueError(k)
    for k, v in man["outputs"].items():
        if digest(rec/k) != v:
            raise ValueError(k)
    for k, v in read_json(sup / "checks.json")["input_sha256"].items():
        if digest((rec if k == "trials.csv" else mod)/k) != v:
            raise ValueError(k)
    sys.path.insert(0, str(mod.parent))
    return mod, rec, sup, base / "local/04_训练输出/E001/cache", read_json(exp / "protocols/E001.json")


def save(repo):
    if STAGE.exists():
        raise FileExistsError(STAGE)
    mod, rec, sup, _, cfg = paths(repo)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from lunargs import series, splat, scene
    for m in (series, splat, scene):
        assert Path(m.__file__).resolve().parent == mod
    print("CPU", sys.version.split()[0], np.__version__, torch.__version__, flush=True)
    serialized = read_json(sup / "checks.json")["controlled_config"]
    # probe.py 的 CONFIG 顺序为 small,large，JSON sort_keys=True 会把 large 移到首位。
    control = dict(serialized, views={k:serialized["views"][k] for k in ("small","large")})
    import inspect
    fit_code = inspect.unwrap(splat._fit).__code__
    keep = {}
    for seed, dm, chunk in JOBS:
        case = (seed, "wide", dm, "P", 11)
        _, angles, images = series.make_input(cfg, case)
        _, ca, ci = series.make_input(control, (seed, "large", dm, "P", 11))
        _, _, wrong = series.make_input(serialized, (seed, "large", dm, "P", 11))
        assert angles == ca and np.array_equal(images, ci)
        assert not np.array_equal(images, wrong)
        key = f"{seed}_{dm}_{chunk}_"
        captured = []

        def extract(frame, event, arg):
            if event == "return" and frame.f_code is fit_code and arg is not None:
                captured.append([arr.detach().numpy().copy() for arr in frame.f_locals["params"]])

        # 读取优化退出后的参数。不调用缓存函数、写结果函数或 02 的测试程序。
        previous = sys.getprofile()
        sys.setprofile(extract)
        try:
            fit = splat.fit_scene(images, angles, cfg["gsd_m"], steps=cfg["steps"], seed=11,
                                  device="cpu", chunk_rows=chunk, smooth_weight=cfg["smooth_weight"])
        finally:
            sys.setprofile(previous)
        assert len(captured) == 1 and torch.get_num_threads() == torch.get_num_interop_threads() == 1
        z, _, logit = captured[0]
        keep[key+"z"] = z * cfg["gsd_m"]
        keep[key+"a"] = (0.995*torch.from_numpy(logit).sigmoid()).numpy()
        keep[key+"input"] = hashlib.sha256(images.tobytes()).hexdigest()
        keep[key+"bad_order_max"] = np.max(np.abs(wrong-images))
        keep[key+"rmse"] = np.sqrt(np.mean((fit["fitted"].astype(float)-images)**2))
        for name in ["mode_m","mean_m","median_m","opacity","spread_m"]:
            keep[key+name] = fit[name]
        print(key, keep[key+"rmse"], flush=True)
    with STAGE.open("xb") as fp:
        np.savez(fp, **keep)


if __name__ == "__main__":
    save(sys.argv[1])
