"""新进程独立加载 R387 场和相机。无原照、无初答入口，无训练器实例。"""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

import evidence as e
import stereo78 as s
import stereo78_read as reader
from evidence import need, sha, load, unpack


def inspect(root):
    start = perf_counter()
    manifest = load(root/"manifest.json")
    for name, value in manifest["files"].items():
        f = (root/name).resolve()
        need(f.is_relative_to(root.resolve()) and sha(f) == value, "digest")
    settings = load(root/"settings.json")
    need(settings["input_hashes"] == manifest["inputs"] and settings["input_index"] == e.INDEX,
         "provenance")
    k = s.Stereo(**settings["camera"])
    native = unpack(root/"native.npz")
    loss = native["loss"]
    D = native["D"]
    need(np.array_equal(D, e.decode(native["code16"]), equal_nan=True), "disparity")
    need(np.isfinite(D).sum() == e.COUNT and loss.sum((1, 2)).tolist() == [196608, 724608],
         "domain")
    gs = s.render41.load_graphdeco()
    cams = k.cameras(gs)
    masks = s.tensor(loss)
    rows = {}
    for name in settings["arms"]:
        folder = root/name
        hist = unpack(folder/"history.npz")
        need(hist["mse"].shape == (settings["steps"], 2) and
             hist["grad_norm"].shape == (settings["steps"], 6) and
             all(np.isfinite(v).all() for v in hist.values()), "trajectory")
        source = unpack(folder/"providers.npz")["source"]
        sel = source >= 0
        ids = np.flatnonzero(sel)
        seed = unpack(folder/"seed.npz")
        supplied = D.ravel()[source[sel]]
        np.testing.assert_allclose(k.chart(seed["xyz"])[:, 2], supplied, rtol=0., atol=1.e-9)
        if name in ("swap", "sparse"):
            np.testing.assert_array_equal(np.sort(supplied), np.sort(D[np.isfinite(D)]))
        else:
            need(len(ids) == D.size, "full seeds")
        rows[name] = {}
        for phase in ("initial", "final"):
            state, views, info = reader.reload_pair(folder/(phase+".npz"), k, cams, masks)
            param = unpack(folder/(phase+"_params.npz"))
            need(np.array_equal(state["id"], ids) and all(np.array_equal(param[t], state[t])
                                                         for t in s.META), "identity")
            x, y, z = state["xyz"].astype(float).T
            # 按公开原生针孔式单独计算。右主点不走共享主点画布。
            u, v, d = param["p"].astype(float).T
            left = 4161.221*x/z+1445.077
            right = 4161.221*(x-.176252)/z+1654.136
            err = max(float(abs(diff).max()) for diff in
                      (left-u, 4161.221*y/z+216.186-v, left-right-(d-209.059),
                       right-(u-d+209.059)))
            need(err < .002, "physical reprojection")
            q = param["q"].astype(float)
            rebuilt = dict(quat=q/np.linalg.norm(q, axis=1, keepdims=True),
                           scale=np.exp(param["s"].astype(float)),
                           alpha=expit(param["a"][:, 0].astype(float)),
                           gray=expit(param["c"][:, 0].astype(float)))
            for key, value in rebuilt.items():
                np.testing.assert_allclose(value, state[key], atol=2.e-7, rtol=2.e-6)
            checks = []
            for i, eye in enumerate(("left", "right")):
                stored = unpack(folder/(phase+"_"+eye+".npz"))
                val = views[i]
                diff = reader.witness(val, stored)
                need(diff["max_gray"] < 1.e-5 and diff["max_alpha"] < 1.e-5 and
                     diff["max_z_mm"] < .02 and diff["lost"] == diff["gained"] == 0, "stereo")
                need(np.array_equal(stored["radius"], val["radius"]) and
                     np.array_equal(stored["mass"] > 0, val["mass"] > 0), "contribution domain")
                np.testing.assert_allclose(val["mass"], stored["mass"], rtol=2.e-5, atol=1.e-7)
                checks.append(diff)
            rows[name][phase] = dict(px=err, checks=checks, min_eigen_m2=info["eigen_m2"][0])
    return dict(manifest_sha256=sha(root/"manifest.json"), files=len(manifest["files"]),
                bytes=sum((root/key).stat().st_size for key in manifest["files"]),
                seconds=perf_counter()-start, reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                arms=rows)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2, allow_nan=False))
