"""仅 CPU 人工集成测试。复用冻结 Model/evolve、D 一步、补丁和真实阶段文件读写。"""
import json
import os
from pathlib import Path
import sys
from types import FunctionType
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train67 as t
import train_core
from field import Rig, create


def cpu(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def local_function(fn, **symbols):
    # 新函数的局部命名空间只供 CPU 夹具使用，不改原模块。
    return FunctionType(fn.__code__, dict(fn.__globals__, **symbols), fn.__name__, fn.__defaults__,
                        fn.__closure__)


class CPU:
    def __getattr__(self, key):
        return getattr(torch, key)

    def zeros(self, *args, **kw):
        kw["device"] = "cpu"
        return torch.zeros(*args, **kw)

    def as_tensor(self, *args, **kw):
        kw["device"] = "cpu"
        return torch.as_tensor(*args, **kw)

    @property
    def optim(self):
        return self

    def Adam(self, *args, **kw):
        kw["fused"] = False
        return torch.optim.Adam(*args, **kw)


class CpuModel(train_core.Model):
    __init__ = local_function(train_core.Model.__init__, tensor=cpu, torch=CPU())


CpuModel.evolve = torch.no_grad()(local_function(train_core.Model.evolve.__wrapped__,
                                               torch=CPU(), Model=CpuModel))
cpu_checkpoint = local_function(t.checkpoint, Model=CpuModel)


class FakeCamera:
    """可微小张量夹具，供反传与导出测试；不能模拟 DGR 的准确性。"""
    def __init__(self, eye, k):
        self.eye = eye
        self.k = k

    def __call__(self, means3D, means2D, opacities, colors_precomp, scales, rotations):
        k = self.k
        x = means3D
        p = means2D
        offset = (.3*x[:, 0]+.2*x[:, 1]+.1*x[:, 2]+scales[:, 0]+rotations[:, 1]
                  +.6*p[:, 0]-.2*p[:, 1]+.04*self.eye)
        a = (opacities[:, 0]*torch.sigmoid(offset))[:, None]
        idx = (torch.arange(len(x))*17+37*self.eye) % (k.width*k.height)
        result = torch.zeros(k.height*k.width, 3).index_add(0, idx, a*colors_precomp)
        return result.reshape(k.height, k.width, 3).permute(2, 0, 1), torch.ones(len(x))


def test_patch(model, samples):
    images, valid, support = samples
    dummy = [dict(n=int(v.sum()), coverage=0) for v in valid]
    result = t.patches(model, samples, dummy)
    for eye, name in enumerate(("left", "right")):
        n = model.k.height*model.k.width
        grid = torch.full_like(valid[eye], torch.nan, dtype=torch.float64)
        gate = torch.full_like(grid, torch.nan)
        for j in range(1, 65):
            with torch.no_grad():
                _, penalty, g, x, y = t.terms(model, eye, images, valid, j, "DP", support)
            grid[y::8, x::8] = penalty.double()
            gate[y::8, x::8] = g
        assert n == result[name]["pixels"] and torch.isfinite(grid).all()
        assert abs(float(grid.mean())-result[name]["loss"]) < 1e-12
        assert 0 < result[name]["gate_positive"] == int((gate > 0).sum()) < n
    assert result["patch"] > 0
    empty = t.patches(model, (images, valid, ~support), dummy)
    assert empty["patch"] == 0 and empty["left"]["gate_positive"] == 0


def check_folder(path, report):
    manifest = json.loads((path/"predictions.json").read_bytes())
    assert len(manifest["files"]) == 96 and manifest["files"] == t.files(path)
    assert manifest["config"]["code"] and manifest["config"]["synthetic"]
    assert report["frozen_equals_mid"] and len(report["branches"]) == 7
    assert all(v["changed"] == 0 for d in report["repeat"].values() for v in d.values())
    for arm in t.ARMS:
        d = path/arm
        stats = json.loads((d/"stats.json").read_bytes())
        assert stats["method"] == arm and sorted(stats["phases"]) == sorted(t.PHASE.values())
        assert [v["step"] for v in stats["gradients"]] == [10, 60, 120]
        assert len(stats["trace"]) == 13
        assert [v["step"] for v in stats["changes"]] == ([40, 80] if arm in t.SECOND else [40])
        for suffix in [".npz", "_view.npz", "_right.npz"]:
            assert t.sha(d/("mid"+suffix)) == t.sha(path/("frozen"+suffix))
        with np.load(d/"mid.npz") as m, np.load(d/"final.npz") as f:
            if arm in ("C1S0", "XYZ", "QSA"):
                assert np.array_equal(m["gray"], f["gray"])
            if arm == "QSA":
                assert np.array_equal(m["xyz"], f["xyz"])
            if arm == "XYZ":
                for key in ("scale", "quat", "alpha"):
                    assert np.array_equal(m[key], f[key])
            if arm == "C1S1":
                old = dict(zip(m["id"], m["gray"], strict=True))
                assert np.array_equal(f["gray"], [old[p if b == 80 else i] for i, p, b
                                                   in zip(f["id"], f["parent"], f["born"], strict=True)])
    print("manifest", len(manifest["files"]), "fixed reference and REP exact")


def main():
    t.seed()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t0 = time.perf_counter()
    k = Rig(101, 27, 132., 132., 50., 13., .3)
    y, x = np.mgrid[:k.height, :k.width]
    left = (.52+.19*np.sin(.58*x+.37*y)+.12*np.cos(.85*x-.15*y)).astype("f")
    images = np.stack([left, np.roll(left, -52, axis=1)])
    ok = np.ones_like(images, dtype=bool)
    ok[0, :, :48] = False
    ok[1, :, -48:] = False
    disp = 52.+.24*np.sin(.24*x+.08*y)
    initial = create(k, disp, left)
    cams = [FakeCamera(i, k) for i in range(2)]
    samples = (cpu(images), cpu(ok), torch.ones_like(cpu(ok), dtype=torch.bool))
    model = CpuModel(k, initial)
    test_patch(model, samples)
    scratch = t.ROOT/"local/r348"
    scratch.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=scratch) as root:
        test = Path(root)/"synthetic"
        scripts = ("train67.py", "fork67.py", "test_branching.py", "test_momentum.py")
        code = {p.relative_to(t.ROOT).as_posix(): t.sha(p) for p in (t.HERE/s for s in scripts)}
        cfg = dict(method=list(t.ARMS), code=code, seed=62, synthetic=True)
        result = t.run_branching(model, initial, cams, images, ok, samples, test,
                                 cfg, save_stage=cpu_checkpoint)
        check_folder(test, result)
        try:
            t.run_branching(model, initial, cams, images, ok, samples, test, cfg,
                            save_stage=cpu_checkpoint)
        except ValueError as exc:
            assert str(exc) == "new run"
        else:
            raise AssertionError("accepted existing run")
    assert not torch.cuda.is_initialized()
    print("synthetic CPU", torch.__version__, "seconds", round(time.perf_counter()-t0, 2))


if __name__ == "__main__":
    main()
