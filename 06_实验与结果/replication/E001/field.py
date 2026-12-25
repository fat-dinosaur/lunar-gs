"""只允许一个指定案例提参。后续从本地 CPU 检查点重建读出，不训练。"""
import argparse
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from inputs import (Case, LOCAL, OUTPUTS, array_sha, json_bytes, load_design, np,
                    pinned_rows, read_fit, require, save, scenes, sha)

PICK = Case(1193, "wide", 4, "P", 11)
FILE = LOCAL / (PICK.tag + "_field.npz")
PARAMS = ("z_px", "gray_logit", "opacity_logit", "backgrounds")


def capture(cfg, images, angles, stamp, opt):
    from lunargs import splat

    handles = []
    initializer = splat._initialize

    def trace(*args):
        # 优化器原位更新这些参数。退出 fit_scene 后才脱离计算图并保存。
        result = initializer(*args)
        handles.append(result)
        return result

    require(not FILE.exists(), "已有检查点，去掉 --capture 后复读")
    with patch.object(splat, "_initialize", trace):
        direct = splat.fit_scene(images, angles, cfg["gsd_m"], steps=cfg["steps"],
                                 seed=PICK.init, device="cpu", **asdict(opt))
    (params, bg), = handles
    arrays = dict(zip(PARAMS[:3], (p.detach().numpy().copy() for p in params), strict=True))
    arrays["backgrounds"] = np.stack([v.detach().numpy() for v in bg])
    LOCAL.mkdir(parents=True, exist_ok=True)
    with FILE.open("xb") as stream:
        np.savez_compressed(stream, case=PICK.tag, signature=stamp["input_signature"],
                            direct_sha=sha(json_bytes({k: array_sha(direct[k]) for k in OUTPUTS})),
                            **arrays)


def reread(field, gsd, angles, opt):
    """从磁盘取回的参数，用冻结渲染器同时验证三读出、W、离散度与全部训练视图。"""
    import torch
    from lunargs import splat

    z, g, a, bg = (torch.from_numpy(field[k]) for k in PARAMS)
    h, w = z.shape
    renders = []
    with torch.no_grad():
        for strip in splat._strips(h, w, opt.chunk_rows, "cpu", opt):
            r = splat._render((z, g, a), strip, 0., 0., extract_gsd=gsd)
            r["fitted"] = torch.stack([splat._render((z, g, a), strip, v, b)
                                       for v, b in zip(angles, bg, strict=True)])
            renders.append(r)
    return {k: torch.cat([r[k] for r in renders], dim=-2).numpy() for k in OUTPUTS}


def nadir64(field, gsd, sigma):
    """独立的垂直视角计算，直接在每个中心周围收集 5×5 项，不用分条或分块。"""
    from numpy.lib.stride_tricks import sliding_window_view

    def window(x):
        return sliding_window_view(np.pad(x, 2), (5, 5)).reshape(*x.shape, 25)

    z = window(field["z_px"].astype(float)) * gsd
    amp = window(0.995 / (1 + np.exp(-field["opacity_logit"].astype(float))))
    dy, dx = np.mgrid[-2:3, -2:3]
    alpha = amp * np.exp(-(dx*dx + dy*dy).ravel() / (2*sigma*sigma))
    order = np.argsort(-z, axis=-1, kind="stable")
    heights = np.take_along_axis(z, order, axis=-1)
    front = np.take_along_axis(alpha, order, axis=-1)
    transmission = np.ones_like(front)
    transmission[..., 1:] = np.cumprod(1 - front[..., :-1], axis=-1)
    hits = front * transmission
    mass = hits.sum(axis=-1)
    require(np.all(mass > 1e-6), "样例存在无贡献像元")
    mid = np.argmax(hits.cumsum(axis=-1) >= mass[..., None]/2, axis=-1)
    peak = np.argmax(hits, axis=-1)
    i, j = np.indices(mass.shape)
    return dict(mean_m=(heights * hits).sum(axis=-1)/mass, median_m=heights[i, j, mid],
                mode_m=heights[i, j, peak], opacity=mass)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--capture", action="store_true", help="仅首次执行，限定一次 100 步 CPU 拟合")
    args = parser.parse_args()
    cfg, run = load_design()
    _, images = scenes(cfg, PICK)
    angles = cfg["views"][PICK.views]
    cache, stamp = read_fit(args.cache / (PICK.tag+".npz"), cfg, PICK, run, images, pinned_rows())

    import torch
    from lunargs import splat
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    opt = splat._Options(chunk_rows=cfg["chunk_rows"], smooth_weight=cfg["smooth_weight"])
    if args.capture:
        capture(cfg, images, angles, stamp, opt)
    require(FILE.is_file(), "缺少 R1 本地检查点，首次使用 --capture")
    with np.load(FILE, allow_pickle=False) as state:
        require(str(state["case"]) == PICK.tag and str(state["signature"]) == stamp["input_signature"],
                "检查点输入签名不符")
        field = {k: state[k] for k in PARAMS}
        direct_sha = str(state["direct_sha"])
    digests = {k: array_sha(a) for k, a in field.items()}
    replay = reread(field, cfg["gsd_m"], angles, opt)
    reread_hashes = {k: array_sha(a) for k, a in replay.items()}
    require(sha(json_bytes(reread_hashes)) == direct_sha, "重读与单次拟合末端不同")
    delta = {k: float(np.max(np.abs(replay[k] - cache[k]))) for k in OUTPUTS}
    require(direct_sha == stamp["outputs_sha256"], f"单次拟合与旧缓存不同 {delta}")
    alt = nadir64(field, cfg["gsd_m"], opt.sigma_xy_px)
    diff = {k: float(np.max(np.abs(v - replay[k]))) for k, v in alt.items()}
    require(max(diff.values()) <= 2e-6, f"独立垂直读出超差 {diff}")
    threshold = cfg["opacity_threshold"]
    valid = replay["opacity"] >= threshold
    require(np.array_equal(valid, alt["opacity"] >= threshold), "独立 W 掩膜不同")
    m = cfg["margin_px"]
    target = np.zeros_like(valid)
    target[m:-m, m:-m] = True
    result = dict(case=PICK.tag, **stamp, device="cpu", torch=torch.__version__,
                  threads=torch.get_num_threads(), angles_deg=angles, gsd_m=cfg["gsd_m"],
                  steps=cfg["steps"], options=asdict(opt), parameters_sha256=digests,
                  field_sha256=sha(json_bytes(digests)), grid_shape=list(valid.shape),
                  direct_sha256=direct_sha, reread_sha256=reread_hashes,
                  max_abs_reread_minus_legacy=delta, max_abs_numpy64_minus_reread=diff,
                  valid_target_sha256=array_sha(target & valid), valid_target=int((target & valid).sum()),
                  valid_full=int(valid.sum()), threshold=threshold, numpy64_same_mask=True)
    save("field.json", json_bytes(result))
    print(PICK.tag, "原缓存、单次拟合、检查点重读一致。独立读出最大绝对差", diff)


if __name__ == "__main__":
    main()
