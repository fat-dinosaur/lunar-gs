"""只读两份 E002 缓存，独立检验 R002 的投影、遮挡和校正灰度统计。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "src"))
from lunargs.visibility import common_support, stereo_visibility

R002 = "e170dfdf729b60522597661c4655197434ec7465"
REVIEW = "06_实验与结果/reviews/R002/results.json"
METHODS = ("zero", "mean", "median", "mode", "sweep")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(x):
    a = np.ascontiguousarray(x)
    return sha(f"{a.dtype.str} {a.shape}\n".encode() + a.tobytes())


def references():
    # 11 分支尚无 R002 文件。只读审稿所指的已提交快照，绝不导入其实现。
    raw = subprocess.check_output(["git", "show", f"{R002}:{REVIEW}"], cwd=ROOT)
    review = json.loads(raw)

    def checked(name):
        payload = (ROOT / name).read_bytes()
        require(sha(payload) == review["git_sha256"][name], f"冻结输入变化 {name}")
        return json.loads(payload)

    cfg = checked("06_实验与结果/protocols/E002.json")
    model = checked("01_基础知识/affine_a11/coefficients.json")
    require((cfg["n"], cfg["margin_px"], cfg["gsd_m"], cfg["stereo"]["max_abs_m"])
            == (64, 12, .6, 12), "E002 窗口或上界变化")
    # 用 SVD 求齐次投影的零空间，不调用原相机实现或审稿的叉积实现。
    matrices = np.array([model["cameras"][pid]["A"] for pid in cfg["pids"]])
    rays = np.linalg.svd(matrices, full_matrices=True)[2][:, -1]
    slopes = rays[:, :2]/rays[:, 2:]
    e = slopes[0] - slopes[1]
    e /= np.linalg.norm(e)
    angles = np.degrees(np.arctan(slopes @ e))
    np.testing.assert_allclose(angles, review["geometry"]["angles_deg"], rtol=0, atol=1e-11)
    return cfg, angles, review, sha(raw)


def read_cache(folder, cfg, angles):
    # 旧表只对照文件摘要，不读取原生格点值，不参与任何筛选。
    names = ("manifest.json", "summary.json", "trials.csv", "surfaces.npz")
    hashes = {name: sha((folder / name).read_bytes()) for name in names}
    manifest = json.loads((folder / "manifest.json").read_bytes())
    require(manifest["id"] == "E002" and not manifest["dirty_inputs"], "缓存身份不符")
    for name in ("summary.json", "trials.csv"):
        require(manifest["outputs"][name] == hashes[name], f"旧表摘要不符 {name}")
    geometry = json.loads((folder / "summary.json").read_bytes())["geometry"]
    np.testing.assert_allclose(angles, geometry["angles_deg"], rtol=0, atol=1e-11)
    with np.load(folder / "surfaces.npz", allow_pickle=False) as f:
        require(sorted(f.files) == sorted((*METHODS, "images", "opacity")), "数组键不符")
        arrays = {k: f[k] for k in f.files}
    for key, a in arrays.items():
        shape = (2, 64, 64) if key == "images" else (64, 64)
        require(a.shape == shape and a.dtype.kind == "f", f"{key} 数组规格不符")
    require(np.isfinite(arrays["images"]).all() and np.isfinite(arrays["opacity"]).all(),
            "灰度图或 W 不是有限值")
    for name in ("mean", "median", "mode"):
        np.testing.assert_array_equal(np.isfinite(arrays[name]),
                                      arrays["opacity"] >= cfg["opacity_threshold"])
    return hashes, manifest, arrays


def gray_pair(images, r):
    """只在可见性判定结束后取两幅校正灰度图。使用二维一阶插值。"""
    row = np.indices(r.target.shape)[0][r.sampleable]
    out = np.full_like(r.u_px, np.nan)
    for v in range(2):
        col = r.u_px[v][r.sampleable].clip(0, images.shape[2]-1)
        out[v, r.sampleable] = map_coordinates(
            images[v].astype(float), [row, col], order=1, prefilter=False, mode="constant",
            cval=np.nan)
    return out


def photo(pair, mask):
    a, b = pair[:, mask]
    require(np.isfinite(a).all() and np.isfinite(b).all(), "灰度采样越界")
    corr = None
    if len(a) > 1:
        x, y = a-a.mean(), b-b.mean()
        norm = np.sqrt(np.sum(x*x) * np.sum(y*y))
        if norm:
            corr = float(np.sum(x*y)/norm)
    return dict(n=int(a.size), mae=float(np.abs(a-b).mean()) if a.size else None,
                correlation=corr)


def per_view(mask):
    return mask.sum(axis=(1, 2)).tolist()


def mask_stats(r):
    return dict(**r.counts(), invalid=int(r.invalid.sum()), outside=per_view(r.out_of_frame),
                occluded=per_view(r.occluded), edge_risk=per_view(r.unknown_edge),
                gap_risk=per_view(r.unknown_gap), reversed_edges=per_view(r.reversed_edges),
                collapsed_edges=per_view(r.collapsed_edges),
                mask_sha256={k: array_hash(getattr(r, k)) for k in
                             ("sampleable", "visible", "supported", "occluded",
                              "unknown_edge", "unknown_gap", "folded_edges")})


def risk_counts(results, shared):
    edge = shared.visible & np.logical_or.reduce([r.unknown_edge.any(0) for r in results.values()])
    gap = shared.visible & np.logical_or.reduce([r.unknown_gap.any(0) for r in results.values()])
    require(np.array_equal(shared.visible & ~(edge | gap), shared.supported), "未知类别不闭合")
    return dict(edge_only=int((edge & ~gap).sum()), gap_only=int((gap & ~edge).sum()),
                both=int((edge & gap).sum()))


def verify(heights, images, cfg, angles, expected):
    def analyze(border):
        return {k: stereo_visibility(z, angles, cfg["gsd_m"], margin_px=cfg["margin_px"],
                                     context_margin_px=border, z_max_m=cfg["stereo"]["max_abs_m"])
                for k, z in heights.items()}

    full, core = analyze(0), analyze(cfg["margin_px"])
    shared, cropped = common_support(full), common_support(core)
    common = shared.sampleable
    require((shared.target.sum(), common.sum(), shared.visible.sum()) ==
            (expected["n_target"], expected["n_common"], expected["n_visible_all"]),
            "共同支持与 R002 不同")
    require(np.array_equal(common, cropped.sampleable), "遮挡上下文改变了采样域")
    report = {}
    for name, r in full.items():
        ref = expected["methods"][name]
        require(not (core[name].occluded & ~r.occluded).any(), "扩大上下文意外消除遮挡")
        counts = dict(n_links=int(np.isfinite(r.du_px[0]).sum()),
                      reversed_links=per_view(r.folded_edges),
                      hidden_per_view=per_view(r.occluded & common),
                      hidden_either=int((common & ~r.visible).sum()),
                      hidden_either_core=int((common & ~core[name].visible).sum()))
        require(counts == ref["visibility"], f"{name} 折叠或遮挡计数不同")
        samples = gray_pair(images, r)
        comparisons = dict(own=r.sampleable, common=common, own_visible_on_common=common & r.visible,
                           visible_all=shared.visible)
        metrics = {key: photo(samples, mask) for key, mask in comparisons.items()}
        for key, values in metrics.items():
            require(values["n"] == ref[key]["n"], f"{name} {key} 灰度分母不同")
            for field in ("mae", "correlation"):
                np.testing.assert_allclose(values[field], ref[key][field], rtol=0, atol=1e-10)
        # 额外列出已知折线下的单法覆盖和固定上界的敏感性，均不回灌预测。
        metrics["own_visible"] = photo(samples, r.visible)
        metrics["supported_all"] = photo(samples, shared.supported)
        report[name] = dict(r002_counts=counts, full_context=mask_stats(r),
                            core_context=mask_stats(core[name]), gray=metrics)
    return dict(full=shared.counts(), core=cropped.counts(), methods=report,
                visible_risks_full=risk_counts(full, shared),
                visible_risks_core=risk_counts(core, cropped),
                common_mask_sha256={k: array_hash(getattr(shared, k))
                                    for k in ("sampleable", "visible", "supported")})


def audit(cache, repeat):
    require(cache.resolve() != repeat.resolve(), "需要两个不同缓存目录")
    cfg, angles, review, digest = references()
    hashes, a, x = read_cache(cache, cfg, angles)
    again, b, y = read_cache(repeat, cfg, angles)
    require(hashes == review["e002_sha256"], "原缓存与 R002 散列不同")
    require(a["revision"] == review["revision"], "原运行版本不同")
    require({k: v for k, v in a.items() if k != "revision"} ==
            {k: v for k, v in b.items() if k != "revision"}, "两份运行清单有额外变更")
    for file in ("summary.json", "trials.csv", "surfaces.npz"):
        require(hashes[file] == again[file], f"复跑文件不同 {file}")
    for k, data in x.items():
        require(array_hash(data) == array_hash(y[k]), f"复跑数组不同 {k}")
    # 两个缓存逐字节相同，仍分别重算以确认输出稳定。
    def one(arrays):
        return verify({k: arrays[k] for k in METHODS}, arrays["images"], cfg,
                      angles, review["photometry"])

    report = one(x)
    require(report == one(y), "复跑诊断不同")
    return dict(r002_revision=R002, r002_sha256=digest, run_revisions=[a["revision"], b["revision"]],
                cache_sha256=hashes, repeat_sha256=again,
                arrays={k: dict(shape=list(v.shape), dtype=v.dtype.str, finite=int(np.isfinite(v).sum()),
                                sha256=array_hash(v)) for k, v in x.items()},
                angles_deg=angles.tolist(), gsd_m=cfg["gsd_m"], margin_px=cfg["margin_px"],
                assumed_ceiling_m=cfg["stereo"]["max_abs_m"], identical_diagnostics=True, **report)


def benchmark(cache, result):
    """单独量测单法双景诊断耗时，不写入可重复的数值快照。"""
    from timeit import repeat
    with np.load(cache / "surfaces.npz", allow_pickle=False) as f:
        for method in METHODS:
            z = f[method]

            def call():
                return stereo_visibility(z, result["angles_deg"], result["gsd_m"],
                                         margin_px=result["margin_px"],
                                         z_max_m=result["assumed_ceiling_m"])

            call()
            elapsed = np.array(repeat(call, number=40, repeat=5)) * 1000/40
            print(f"{method} 5 组各 40 次，每次耗时中位 {np.median(elapsed):.3f} ms", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="逐字比较已提交的诊断快照")
    parser.add_argument("--benchmark", action="store_true", help="附报逐方法耗时")
    args = parser.parse_args()
    result = audit(args.cache, args.repeat)
    if args.benchmark:
        benchmark(args.cache, result)
    text = json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(text == (HERE / "e002.json").read_text(encoding="utf8"), "本地环境的快照不同")
        print("R002 与两次缓存核对通过", result["full"], result["core"])
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
