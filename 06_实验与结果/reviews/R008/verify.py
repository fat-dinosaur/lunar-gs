"""封存后检查。合成反例、三地块替代求交及原生投影、全域照相角敏感性。"""
import argparse
import json
from pathlib import Path

from inputs import HERE, Inputs, SITES, PIDS, np, require, file_sha
from scipy.ndimage import map_coordinates
import terrain
import light


def examples():
    # 断开的两端不可跨洞连边。相邻残差加常数不改变差分。
    rc = np.array([[0, 0], [0, 2], [1, 2]])
    e, s = terrain.links(rc)
    require(not len(e) and s.tolist() == [[1, 2]], "跨洞")
    addresses = np.indices((6, 6)).reshape(2, -1).T
    ij = terrain.links(addresses)
    mask = np.ones(36, bool)
    mask[14] = False
    for offset in (0, 123):
        m = terrain.measure(np.arange(36.)+offset, mask, ij)
        require(m["east"] == m["south"] == 28 and m["edge_mae_m"] == 3.5, "差分或边权")
    require(terrain.measure(np.arange(36.), np.arange(36)<29, ij)["mae_m"] is None, "点数门槛")
    # 两端目标中心包括 12 和 51，交点移出目标后必须退出。
    base = np.array([[12., 51., 12., 51.], [30., 30., 30., 30.]])
    shift = np.array([[0, 0, -.002, .002], [0, 0, 0, 0]])
    out = terrain.intersect(np.full((64, 64), 1.), base, shift, np.ones(4), 1737400)
    np.testing.assert_equal(out, [1, 1, np.nan, np.nan])
    # 非轴对齐的反整正。原生列随整正行变化，直接翻原生窗口不会相等。
    y, x = np.indices((100, 100))
    jac = np.array([[1., .2], [-.1, 1.]])
    cam = dict(jac=jac, b=np.array([49., 49.]), raw=x+3*y, gain=.01, bias=-1.)
    images = np.broadcast_to(np.arange(64.)[:, None], (2, 64, 64))
    test = light.sample([cam]*2, images, [light.C]*2, True)
    u, v = light.C - 31.5, 31.5-light.R
    expected = .01*(196 + .7*u + 3.2*v)-1
    np.testing.assert_allclose(test[0, 1], expected, atol=1e-13)
    np.testing.assert_allclose(test[1, 1], np.clip(expected, 0, 1), atol=1e-13)
    np.testing.assert_array_equal(test[2, 1], 63-light.R)
    small = light.metrics(test, np.arange(1600).reshape(40, 40)<99)
    require(small["clip_mae"] is None, "亮度门槛")
    # 非整数样点检查先插值再截断。
    cam["raw"] = ((x % 2)*3.).astype(float)
    cam.update(jac=np.eye(2), gain=1, bias=0, b=np.array([50., 50.]))
    clip = light.sample([cam]*2, images, [light.C]*2, False)
    np.testing.assert_allclose(clip[0], 1.5)
    np.testing.assert_allclose(clip[1], 1.)


def focus(d, site, z, cams, images, phi, shear, angles):
    rc, base, step, up = terrain.geometry(d, site, phi, shear)
    ref, quality = terrain.samples(d.root / "local/a11", rc)
    valid = np.isin(quality, d.cfg["quality"])
    heights, max_dz, max_light = {}, 0., 0.
    for name, surface in z.items():
        # 固定点迭代与 SciPy 栅格插值，独立核对逐格二次求根。
        solved = terrain.intersect(surface, base, step, up, d.radius)
        current = np.zeros(len(up))
        for _ in range(16):
            p = base + step*np.nan_to_num(current)
            current = map_coordinates(surface, p[::-1], order=1, prefilter=False)
        current[~np.all((p >= 12) & (p <= 51), axis=0)] = np.nan
        observed = (current+d.radius)/up - d.cfg["radius_m"]
        np.testing.assert_allclose(observed, solved, rtol=0, atol=1e-8, equal_nan=True)
        max_dz = max(max_dz, float(np.nanmax(abs(observed-solved))))
        heights[name] = observed
        _, cols, _ = light.geometry(surface, angles)
        values = light.sample(cams, images, cols, name == "wrong_rows")
        for i, cam in enumerate(cams):
            row = 63-light.R if name == "wrong_rows" and i == 1 else light.R
            cr = np.stack([cols[i], row], axis=-1)-31.5
            sl = cr @ cam["jac"].T + cam["b"]
            arr = map_coordinates(cam["raw"], sl[..., ::-1].transpose(2, 0, 1), order=1,
                                  prefilter=False)
            max_light = max(max_light, float(np.max(abs(cam["gain"]*arr+cam["bias"]-values[0, i]))))
    # 地址栅格化后沿两轴作差。与按地址字典建邻边的实现比较。
    observed = valid & np.isfinite(heights["init"]) & np.isfinite(heights["refined"])
    u, v = (rc - rc.min(axis=0)).T
    own = {}
    for key in ("init", "refined"):
        raster = np.full((u.max()+1, v.max()+1), np.nan)
        raster[u[observed], v[observed]] = heights[key][observed]-ref[observed]
        edges = np.concatenate([np.diff(raster, axis=i).ravel() for i in (0, 1)])
        own[key] = float(np.nanmean(abs(edges)))
    sealed = json.loads((HERE / "summary.json").read_bytes())["focus"]
    row = next(r for r in sealed if r["site"] == site)
    require(row["edges"] == np.isfinite(edges).sum(), "邻边数")
    for k, value in own.items():
        require(abs(value-row[k+"_m"]) < 1e-8, "邻边损失")
    require(max_light < 1e-11, "双线性差异")
    return dict(max_dz_m=max_dz, max_iof_normalized=max_light, primary=own)


def anchor(d, z, images, cams, phi, shear, angles):
    # g13 独立采用开发区原生仿射系数，直接投 ESU 三维点，含错行第二景。
    angle0, skew, theta, _ = d.fixed()
    e = np.array([np.cos(angle0), np.sin(angle0)])
    f = np.array([-e[1], e[0]])
    max_px = max_gray = max_edge = 0.
    for name, surface in z.items():
        masks, cols, _ = light.geometry(surface, angles)
        values = light.sample(cams, images, cols, name == "wrong_rows")
        known = masks["sampleable"]
        h = surface[light.R, light.C][known]
        x = .6*(light.C[known]-31.5)
        for i, (pid, cam) in enumerate(zip(PIDS, cams)):
            row = 63-light.R if name == "wrong_rows" and i == 1 else light.R
            y = .6*(row[known]-31.5)
            q = x[:, None]*e+(y-skew*h)[:, None]*f
            origin = d.windows["g13", pid]
            sl = np.array(d.anchor[pid]["b"])-[int(origin["left"]), int(origin["top"])]
            truth_sl = np.column_stack([q, h]) @ np.array(d.anchor[pid]["A"]).T + sl
            rec_sl = np.stack([cols[i][known]-31.5, y/.6], axis=1) @ cam["jac"].T+cam["b"]
            max_px = max(max_px, float(np.linalg.norm(truth_sl-rec_sl, axis=1).max()))
            interp = map_coordinates(cam["raw"], truth_sl.T[::-1], order=1, prefilter=False)
            max_gray = max(max_gray, float(abs(interp*cam["gain"]+cam["bias"]-values[0, i][known]).max()))
    rows, _ = terrain.score(d, "g13", z, angle0, skew, {"main": ["init","refined"]})
    alt, _ = terrain.score(d, "g13", z, phi, shear, {"main": ["init","refined"]})
    for a, b in zip(rows, alt):
        max_edge = max(max_edge, abs(a["edge_mae_m"] - b["edge_mae_m"]))
    require(max_px < 1e-5 and max_gray < 1e-5 and max_edge < 1e-5, "g13 独立投影差异")
    return dict(max_native_px=max_px, max_gray_abs=max_gray, max_edge_mae_change_m=max_edge)


def verify(root):
    require(file_sha(HERE/"seal.json") == "477d1336f7b3208aabcb44a0a5512043edefc9707d68b96851b1a802f56373b3",
            "初次封存变化")
    seal = json.loads((HERE/"seal.json").read_bytes())
    for path, sha in seal["output"].items():
        require(file_sha(HERE/path) == sha, path)
    examples()
    d = Inputs(root)
    report = {}
    flips = 0
    for site in SITES:
        a, _ = d.read_model(site)
        cams, phi, shear, angles, _ = d.calibrate(site, a["images"])
        z = {k: a[k] for k in d.cfg["methods"]}
        if site in ("g01","g13","g25"):
            report[site] = focus(d, site, z, cams, a["images"], phi, shear, angles)
        if site == "g13":
            report["anchor"] = anchor(d, z, a["images"], cams, phi, shear, angles)
        for surface in z.values():
            nominal = light.geometry(surface, angles)[0]
            for delta in (-1e-6, 1e-6):
                new = light.geometry(surface, angles + [delta, 0])[0]
                flips += sum(int(np.count_nonzero(nominal[k] ^ new[k])) for k in nominal)
    report["theta1_probe_mask_bit_changes"] = flips
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    verify(parser.parse_args().root)
