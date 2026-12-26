"""开发模拟、可行对上界、格外和抽样校验。无数据入口，不读设计批次。"""

import csv
import json
from dataclasses import replace
from pathlib import Path

from finite import np, ndtr, ndtri, ALPHA, GAMMA, P, X, SHAPES, Camera, certify, image, Z
from null_fixed import regression

HERE = Path(__file__).resolve().parent
THETA = np.array([0.45, 0.135, 0.025, 0.07, -0.015])


def rng(i):
    return np.random.Generator(np.random.PCG64(618031 + i))


def guided(c):
    # 只生成首图 U，真偏差 e=0，但可让证书覆盖非零 e。
    z, v = rng(0).standard_normal((2, len(P)))
    return P @ THETA + c.ref * (z + v)


def simple_pair(c):
    # 两世界首图相同。视向取各分量最接近 0 的可行值。
    t = c.view()
    d = c.lo * (t - np.clip(t, -c.tangent, c.tangent))
    candidates = []
    for s in SHAPES:
        for scale in np.linspace(0.0, 1.0, 21):
            p = np.clip(scale * d / 2, -c.shift, c.shift)
            a = image(THETA, np.r_[-p, 0.0, 0.0, 0.0], None)
            b = image(THETA, np.r_[p, 0.0, d], s)
            candidates.append((np.linalg.norm(a - b), SHAPES.index(s), scale))
    norm, idx, scale = min(candidates)
    # 扩展模型容许光滑残差场时，取另一对精确同貌构造，见 aliases.py。
    if c.warp >= np.linalg.norm(d) / 4 and c.shift >= np.max(abs(d)) / 4:
        norm, idx, scale = 0.0, 0, -1.0
    return dict(
        pair_norm=norm,
        shape_id=idx,
        scale=scale,
        upper_raw=ndtr(norm / c.new - ndtri(1 - ALPHA)),
        upper_diff=ndtr(norm / c.sigma() - Z),
    )


def check_nodes(c, r, direct=False):
    """用实相机参数、非节点、置信盒角点、模板扰动、任意像素残差进行压力抽查。"""
    gen = rng(1)
    n = 128
    est, rad, _, _ = r["box"]
    theta = est + gen.choice([-1.0, 1.0], (n, 5)) * rad
    pm = gen.uniform(-1.0, 1.0, (n, 3)) * [c.shift, c.shift, c.roll]
    d = gen.uniform(c.lo, c.hi, (n, 1)) * (c.view() + gen.uniform(-c.tangent, c.tangent, (n, 2)))
    gain = gen.choice([-1.0, 1.0], n) * c.gain
    bias = gen.choice([-1.0, 1.0], n) * c.bias
    result = []
    k = r["k"]
    for pit in (False, True):
        vals = []
        for j in range(n):
            s = list(SHAPES[j % 3])
            angle = gen.uniform(-np.pi, np.pi)
            s[0] += c.center_pad * np.cos(angle)
            s[1] += c.center_pad * np.sin(angle)
            s[2] += gen.choice([-1.0, 1.0]) * c.width_pad
            field = None
            if c.warp:
                phi = gen.uniform(-np.pi, np.pi, X.shape)
                field = (c.warp * np.cos(phi), c.warp * np.sin(phi))
            arr = image(theta[j], np.r_[pm[j], d[j] * pit], s if pit else None, field)
            ref = P @ theta[j]
            e1, e2 = c.eps * gen.choice([-1.0, 1.0], (2, len(P)))
            value = (1 + gain[j]) * (arr + e1) + bias[j]
            if not direct:
                value = value - ref - e2
            vals.append(r["w"] @ value)
        signed = 1 if not pit else -1
        worst = signed * np.max(np.array(vals) * signed, axis=0)
        side = r["h1" if pit else "h0"]
        assert (signed * (side["bound"] - worst) >= -1.0e-12).all()
        result.append(float(worst[k]))
    return result


def sampling(c, r, direct=False):
    """固定 U 抽样。非节点的两组干扰可不同。直接由两份独立标准正态投影求差。"""
    gen = rng(2)
    n = 200000
    assert r["active"]
    out = {}
    for pit in (False, True):
        shift = np.array([0.85, -0.29]) * (1 - 2 * pit) * c.shift
        d = c.lo * (c.view() + np.array([-0.74, 0.68]) * c.tangent) * pit
        a = image(THETA, np.r_[shift, (0.55 - pit) * c.roll, d], SHAPES[1] if pit else None)
        change = (1 + (1 - 2 * pit) * c.gain) * a + c.bias
        if not direct:
            change -= P @ THETA
        score = r["w"][r["k"]] @ change
        p = ndtr((score - r["cutoff"]) / (c.new if direct else c.sigma()))
        if pit:
            assert p >= r["power"]
        else:
            assert p <= ALPHA - GAMMA
        noise = c.new * gen.normal(size=n)
        if not direct:
            noise -= np.sqrt(2) * c.ref * gen.normal(size=n)
        hits = int((score + noise > r["cutoff"]).sum())
        assert abs(hits - n * p) <= 6 * np.sqrt(n * p * (1 - p)) + 1
        out["pit" if pit else "flat"] = dict(expected=p, n=n, hits=hits, rate=hits / n)
    return out


def cases():
    base = Camera()
    for a in (2, 4, 6, 8):
        yield f"x{a}", replace(base, angle=a)
    yield "y4", replace(base, azimuth=90.0)
    yield "diag4", replace(base, azimuth=45.0)
    yield "locked_all", replace(base, shift=0.0, roll=0.0, gain=0.0, bias=0.0, tangent=0.0)
    yield "expo_only", replace(base, shift=0.0, roll=0.0, tangent=0.0)
    yield "half_shift", replace(base, shift=0.04, cuts=(4, 4, 4, 2, 1))
    yield "wide_shift", replace(base, shift=0.16, cuts=(16, 16, 4, 2, 1))
    yield "coarse", replace(base, cuts=(4, 4, 2, 1, 1))
    yield "fine", replace(base, cuts=(12, 12, 6, 2, 1))
    yield "near_shape", replace(base, center_pad=0.05, width_pad=0.03)
    yield "warp_half_mm", replace(base, warp=0.0005)
    yield "warp_3mm", replace(base, warp=0.003)
    yield "texture", replace(base, eps=0.0001)
    yield "combined", replace(base, center_pad=0.05, width_pad=0.03, eps=0.0001)
    yield "nadir_in_box", replace(base, tangent=float(base.view()[0]))
    yield "quiet8", replace(base, angle=8.0, ref=0.0018, new=0.0026)


def measure(name, c):
    u = guided(c)
    r = certify(u, c)
    est, rad, _, _ = r["box"]
    assert np.all(abs(est - THETA) <= rad)
    pair = simple_pair(c)
    k = r["k"]
    h0, h1 = r["h0"], r["h1"]
    assert r["power"] <= pair["upper_diff"] + 1.0e-10
    assert r["power"] <= pair["upper_raw"] + 1.0e-10
    if name in ("nadir_in_box", "warp_3mm"):
        assert not r["active"] and pair["pair_norm"] < 1.0e-12
    if name == "quiet8":
        assert r["power"] > 0.8
    s0, s1 = check_nodes(c, r)
    row = dict(
        case=name,
        deg=c.angle,
        az=c.azimuth,
        p=c.shift,
        roll=c.roll,
        dt=c.tangent,
        gain=c.gain,
        bias=c.bias,
        center=c.center_pad,
        width=c.width_pad,
        eps=c.eps,
        warp_m=c.warp,
        sigmaD=c.sigma(),
        cuts="x".join(map(str, c.cuts)),
        nodes=h0["nodes"] + h1["nodes"],
        nominal=r["nom"][0],
        free_exp=r["nom"][1],
        free_pose=r["nom"][2],
        gap_raw=r["gap"][0],
        gap_projected=r["gap"][1],
        chosen=k,
        B0=h0["bound"][k],
        B1=h1["bound"][k],
        gap=r["gap"][k],
        grid_gap=h1["grid"][k] - h0["grid"][k],
        interp=h0["interp"][k] + h1["interp"][k],
        shape=h1["shape"][k],
        tail=h0["tail"][k] + h1["tail"][k],
        warp=h0["warp"][k] + h1["warp"][k],
        solve=h1["solve"][k],
        res_m=h1["residual"],
        off_max0=s0,
        off_min1=s1,
        reject=int(not r["active"]),
        lower=r["power"],
        **pair,
    )
    return row, r


def main():
    diagnostics = {"null": regression()}
    data = []
    for name, c in cases():
        row, r = measure(name, c)
        data.append(row)
        if name in ("x4", "quiet8"):
            est, rad, g, h = r["box"]
            diagnostics[name] = dict(
                theta=est.tolist(),
                radius=rad.tolist(),
                grad=g,
                hess=h,
                threshold=r["cutoff"],
                sample=sampling(c, r),
            )
        print(
            name, *(f"{row[k]:.6g}" for k in ("gap", "lower", "upper_diff", "upper_raw")), flush=True
        )
    rows = {row["case"]: row for row in data}
    assert 0 < rows["coarse"]["gap"] < rows["x4"]["gap"] < rows["fine"]["gap"]
    assert rows["x4"]["gap_raw"] < 0 < rows["x4"]["gap_projected"]
    assert rows["warp_half_mm"]["gap"] > 0 and rows["combined"]["reject"]
    with (HERE / "bounds.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()})
    (HERE / "checks.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
