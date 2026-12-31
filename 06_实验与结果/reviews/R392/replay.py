"""独立只读 DGR 重读。单卡新进程，不建优化器，不传照片，不使用训练对象。"""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
import train80_core as u
from train80_core import c, sha, load, arrays, need
import train80 as service
import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(c.HERE.parent/"stereo_gs"))
from render41 import load_graphdeco, cameras


def gpu(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")


def encode(k, s):
    # 按原相机单位从写盘物理场建立读图参数，不用 end 代替物理重读。
    x = s["xyz"]
    pixel = x[:, :2]/x[:, 2:]*[k.fx, k.fy]+[k.cx, k.cy]
    p = np.column_stack([pixel, k.fx*k.base/x[:, 2]])
    logit = lambda t: torch.logit(gpu(s[t]).clamp(1.e-5, 1.-1.e-5))[:, None]
    return [gpu(p), gpu(s["quat"]), gpu(s["scale"]).log(), logit("alpha"), logit("gray")]


@torch.no_grad()
def replay(k, cam, root, folder, phase):
    direct = arrays(folder/(phase+".npz"))
    stored = arrays(root/"ready"/(folder.name+".npz") if phase == "init" else folder/"end.npz")
    record = []
    for tag, param in (("_native", [gpu(stored[t]) for t in c.PARAMS]), ("", encode(k, direct))):
        p, q, s, a, g = param
        x, y, d = p.unbind(1)
        z = k.fx*k.base/d
        xyz = torch.stack([(x-k.cx)*z/k.fx, (y-k.cy)*z/k.fy, z], dim=1)
        wxyz = normalize(q, dim=1)
        a, g, s = a.sigmoid(), g.sigmoid(), s.exp()
        state = arrays(folder/(phase+("_reload" if not tag else "")+".npz"))
        for key, tensor in (("xyz", xyz), ("quat", wxyz), ("alpha", a[:, 0]),
                            ("scale", s), ("gray", g[:, 0])):
            need(np.array_equal(tensor.cpu().numpy(), state[key]), "decoded "+key)
        color = torch.cat([g, torch.ones_like(g), z[:, None]], 1)
        for eye, side in zip(cam, u.SIDES, strict=True):
            pred = eye(means3D=xyz, means2D=torch.zeros_like(xyz), opacities=a,
                       colors_precomp=color, scales=s, rotations=wxyz)[0]
            gray, alpha, depth = pred.unbind(0)
            depth = torch.where(alpha > 1.e-6, depth/alpha.clamp_min(1.e-6), torch.zeros_like(depth))
            original = arrays(folder/(phase+tag+side+".npz"))
            values = (gray, alpha, depth)
            record.append([float(np.abs(t.cpu().numpy().astype(float)-original[key]).max())
                           for t, key in zip(values, ("image", "alpha", "z"), strict=True)])
    return record


def run(root):
    service.free(True)
    start = time.perf_counter()
    manifest = load(root/"predictions.json")
    need(sha(root/"predictions.json") == sha(u.PUBLIC), "seal")
    k = c.Rig(**manifest["config"]["camera"])
    cam = cameras(k, load_graphdeco())
    jobs = [(x, "init") for x in u.ROLES]
    jobs += [(f"b{b}_{j}", "final") for b, order in enumerate(manifest["orders"]) for j in order]
    results = []
    for i, (key, phase) in enumerate(jobs):
        if i % 9 == 0:
            service.free()
        results.extend(replay(k, cam, root, root/key, phase))
    need(np.isfinite(results).all(), "finite replay")
    return dict(predictions=sha(u.PUBLIC), scenes=len(jobs), eye_frames=len(results),
                changed_frames=int((np.array(results) != 0).any(1).sum()),
                max_gray_alpha_z_m=np.max(results, axis=0).tolist(),
                seconds=time.perf_counter()-start, reserved_MiB=torch.cuda.max_memory_reserved()/2**20)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), ensure_ascii=False, indent=2))
