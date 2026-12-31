"""R410 新进程只读复算。核对所有原生帧、角界、Adam 末步和物理场 DGR 双眼。"""
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
from stable90_run import io, st, np, torch, sha, HOME, ORDER, field, unpack, need, load, masks
from refine82_check import recheck


def check_run(k, native, root, role, r0):
    rec = load(root/"complete.json")
    need(rec["seed"] == 78 and rec["steps"] == 60 and rec["arm"] == role and
         rec["initial"] == sha(root.parent/"initial_params.npz"), "start")
    trace = np.load(root/"states.npy", mmap_mode="r", allow_pickle=False)
    end = unpack(root/"final_params.npz")
    opt = unpack(root/"adam.npz")
    diag = unpack(root/"history.npz")
    need(trace.shape == (61, 196608, 12) and diag["log"].shape == (60, 8) and
         np.isfinite(diag["log"]).all() and np.array_equal(diag["steps"], np.arange(1, 61)), "trace")
    need(all(np.isfinite(v).all() for v in opt.values()), "optimizer")
    for pos, source in ((0, native), (-1, end)):
        need(np.array_equal(trace[pos], np.concatenate([source[t] for t in io.api.PARAMS], 1)), "ends")
    q0 = native["q"].astype(float)
    q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
    cap_max = 0.
    for step, x in enumerate(trace):
        need(np.isfinite(x).all() and (x[:, 2] > 0).all(), "finite state")
        if role == "freeze":
            need(np.array_equal(x[:, 3:7], native["q"]), "q changed")
        q = x[:, 3:7].astype(float)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        need(abs(norm-1).max() < 2.e-6, "q norm")
        if role == "limit":
            # 独立按相对四元数虚部的模求弦长，直接用 p 的像素射线。
            q /= norm
            v = q[:, 1:]*q0[:, :1]-q0[:, 1:]*q[:, :1]-np.cross(q0[:, 1:], q[:, 1:])
            length = 2*np.linalg.norm(v, axis=1)
            u, y, d = x[:, :3].astype(float).T
            factor = length*np.exp(x[:, 7:10].astype(float).max(1))*d/k.base
            need(k.fx == k.fy, "focal length")
            for eye in (0, 1):
                ray = np.sqrt(1+((u-k.cx-eye*d)/k.fx)**2+((y-k.cy)/k.fy)**2)
                cap_max = max(cap_max, float((factor*ray/r0[:, eye]).max()))
    # 限角在浮点回写前执行。独立回算时显式报告实际偏差。
    need(cap_max <= .501, "angular budget")
    worst = 0.
    offset = 0
    for name, width, rate in zip(io.api.PARAMS, io.api.DIMS, io.api.RATES, strict=True):
        need(opt[name+"_step"].item() == 60, "Adam count")
        m, v = [opt[name+"_"+f].astype(float) for f in ("exp_avg", "exp_avg_sq")]
        before = trace[-2, :, offset:offset+width].astype(float)
        value = before-rate*m/(1-.9**60)/(np.sqrt(v/(1-.999**60))+1.e-10)
        if name == "q":
            value /= np.linalg.norm(value, axis=1, keepdims=True)
            if role == "freeze":
                value = native["q"]
            if role == "limit":
                # 与训练代码不同，显式从半角求正弦插值，不依赖原投影器。
                u, y, d = end["p"].astype(float).T
                dims = np.stack([np.sqrt(1+((u-k.cx-i*d)/k.fx)**2+((y-k.cy)/k.fy)**2)
                                 for i in (0, 1)], 1)
                L = dims*d[:, None]/k.base*np.exp(end["s"].astype(float).max(1, keepdims=True))
                bound = np.arcsin(np.minimum(1., (.25*r0/L).min(1)))[:, None]
                dot = (value*q0).sum(1, keepdims=True)
                goal = np.where(dot < 0, -value, value)
                half = np.arccos(abs(dot).clip(0, 1))
                t = np.minimum(bound, half)
                s = np.maximum(np.sin(half), 1.e-12)
                result = (np.sin(half-t)*q0+np.sin(t)*goal)/s
                value = np.where(half <= bound, value, result)
        err = abs(value-end[name])
        need((err < 6.e-6+5*np.spacing(abs(end[name]))).all(), "terminal step "+name)
        worst = max(worst, float(err.max()))
        offset += width
    return dict(limit_ratio=cap_max, step_max=worst)


def run(root):
    start = time.perf_counter()
    need(sha(root/"predictions.json") == sha(HOME/"predictions.json"), "seal")
    doc = load(root/"predictions.json")
    need(io.files(root) == dict(doc["files"], **{"predictions.json": sha(HOME/"predictions.json")}), "hashes")
    need(sha(root/"start.json") == sha(HOME/"start.json") == doc["start"], "order seal")
    k = io.camera(root)
    cams = io.backend(k)
    mask = io.api.tensor(masks(k))
    initial = field.read(root/"initial.npz")
    native = unpack(root/"initial_params.npz")
    r0 = st.radii(k, initial)
    replay = {"initial": recheck(k, cams, mask, root, "initial", initial)}
    rows = {}
    for i, role in enumerate(ORDER):
        key = f"b{i//3}_{role}"
        sub = root/key
        rows[key] = check_run(k, native, sub, role, r0)
        replay[key] = recheck(k, cams, mask, sub, "final", initial)
        print(key, rows[key], file=sys.stderr, flush=True)
    report = dict(seal=doc["start"], paths=len(doc["files"]), runs=rows, replay=replay,
                  elapsed=time.perf_counter()-start, **io.budget())
    import json
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
