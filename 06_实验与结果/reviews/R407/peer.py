"""R407 左眼独立计数。--test 只跑内存样例。--root 仅在获准后传入。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

for key in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
ROLES = "free pin narrow edge bridge left tied dual no_anchor no_anchor_narrow".split()
DIRECT = ("free", "no_anchor")
CORE = (384, 512)
FB = 4161.221 * 176.252  # px mm
OFFSET = 209.059


def require(ok, message):
    if not ok:
        raise ValueError(message)


def n(a):
    return int(np.count_nonzero(a))


def read_pf(f, size, crop, record=None):
    """只将指定窗口解码为数值。文件行从下向上。"""
    require(f.readline() == b"Pf\n", "PFM 通道")
    w, h = map(int, f.readline().split())
    require((w, h) == size, "PFM 尺寸")
    scale = float(f.readline())
    require(scale != 0 and np.isfinite(scale), "PFM 比例")
    pos = f.tell()
    length = f.seek(0, 2)
    require(length == pos + w*h*4, "PFM 长度")
    if record is not None:
        require((pos, length, scale) == (record["header"], record["bytes"], record["scale"]),
                "PFM 回执")
    x, y, cols, rows = crop
    require(0 <= x < x+cols <= w and 0 <= y < y+rows <= h, "PFM 裁区")
    out = np.empty((rows, cols))
    for j in range(rows):
        f.seek(pos + 4*((h-1-y-j)*w+x))
        out[j] = np.frombuffer(f.read(4*cols), "<f4" if scale < 0 else ">f4", cols)
    D = out + OFFSET
    require(np.all(D > 0), "参考异常")
    return np.divide(FB, D, out=np.full_like(D, np.nan), where=np.isfinite(D))


def view(z, alpha, primary):
    gate = alpha >= .5 if primary else alpha > 1e-6
    return np.where(gate & (z > 0) & np.isfinite(z), z.astype(float)*1000, np.nan)


def inputs(root):
    package = root / "R406"
    manifest = json.loads((HERE.parent/"R406"/"manifest.json").read_text(encoding="utf8"))
    receipt = json.loads((HERE.parent/"R391"/"receipt.json").read_text(encoding="utf8"))

    def fetch(name, keys, shape):
        raw = (package / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == manifest["files"][name], name)
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            a = [archive[k] for k in keys]
        require(all(x.shape == shape for x in a), name + " 尺寸")
        return a

    code, D = fetch("native.npz", ("code16", "D"), CORE)
    o = code != -3360
    require(n(o) == 50836 and np.array_equal(o, np.isfinite(D)), "原域不符")
    old_d = code[o].astype(float)/16 + OFFSET
    require(np.allclose(D[o], old_d, rtol=0, atol=1e-10), "原码不符")
    old = np.full(CORE, np.nan)
    old[o] = FB / old_d
    center = {}
    for key in DIRECT:
        z, d = fetch(key + "/direct.npz", ("z", "D"), CORE)
        require(np.all(np.isfinite(z) & (z > 0) & (d > 0)), "直接表读数")
        center[key+"_direct"] = z.astype(float)*1000
        require(np.allclose(center[key+"_direct"], FB/d, atol=1e-8, rtol=0), "直接表单位")

    readings = {mode: center.copy() for mode in ("primary", "secondary")}
    for key in ROLES:
        z, a = fetch(key+"/main_left.npz", ("z", "alpha"), (432, 2880))
        box = np.s_[34:418, 1184:1696]
        z, a = z[box], a[box]
        require(np.isfinite(a).all() and np.isfinite(z).all() and np.all((z > 0) == (a > 1e-6)),
                "左读数与覆盖不符")
        for mode in readings:
            readings[mode][key] = view(z, a, mode == "primary")

    with (root/"R391"/"disp0.pfm").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == receipt["sha256"], "参考散列")
        f.seek(0)
        ref = read_pf(f, (2880, 1988), (1184, 802, 512, 384), receipt)
    r = np.isfinite(ref)
    require((n(r & o), n(r & ~o)) == (50380, 145316), "参考分母")
    return ref, old, readings


def summary(pred, truth, domain, edge=False):
    valid = domain & np.isfinite(truth)
    available = np.isfinite(pred)
    answered = valid & available
    missing = valid & ~available
    delta = pred[answered] - truth[answered]
    err = np.abs(delta)
    out = dict(domain=n(domain), raw_answer=n(domain & available), R=n(valid), answer=err.size,
               miss=n(missing), hit=n(err <= 10), near=n(delta < -10), far=n(delta > 10),
               cap100_mm=(np.minimum(err, 100).sum().item()+100*n(missing))/n(valid) if n(valid) else None,
               mae_mm=err.mean().item() if err.size else None)
    if edge:
        strong = valid & (np.abs(truth) > 10)
        out.update(strong=n(strong), strong_miss=n(strong & missing),
                   opposite_or_flat=n(strong & answered & (pred*truth <= 0)))
    require(out["hit"]+out["near"]+out["far"]+out["miss"] == out["R"], "互斥状态")
    return out


def cross(before, after, truth, valid):
    """前者行，后者列，状态按达标、偏近、偏远、未答。"""
    def states(z):
        e = z[valid] - truth[valid]
        return np.select([~np.isfinite(e), e < -10, e > 10], [3, 1, 2], default=0)

    cells = np.bincount(4*states(before)+states(after), minlength=16).reshape(4, 4)
    both = valid & np.isfinite(before) & np.isfinite(after)
    return dict(table=cells.tolist(), gain=int(cells[1:, 0].sum()), loss=int(cells[0, 1:].sum()),
                common=n(both), common_mae_mm=[
                    float(np.abs(z[both]-truth[both]).mean()) if n(both) else None
                    for z in (before, after)])


def h4(a):
    return a[:, 4:] - a[:, :-4]


def verdict(new, old):
    delta = {k: new[k]["hit"] - old[k]["hit"] for k in ("H", "O")}
    same = delta["H"] > 0 and delta["O"] >= 0 and new["all"]["miss"] <= old["all"]["miss"]
    for metric in ("cap100_mm", "mae_mm"):
        a = new["all"][metric]
        b = old["all"][metric]
        delta[metric] = None if a is None or b is None else a-b
        delta["pass_"+metric] = bool(same and a is not None and b is not None and a <= b)
    delta["miss"] = new["all"]["miss"] - old["all"]["miss"]
    return delta


def tabulate(ref, old, maps):
    o = np.isfinite(old)
    r = np.isfinite(ref)
    areas = {"all": np.ones_like(o), "O": o, "H": ~o}
    edges = {"all": areas["all"][:, 4:], "OO": o[:, 4:] & o[:, :-4],
             "HH": ~o[:, 4:] & ~o[:, :-4], "mixed": o[:, 4:] != o[:, :-4]}
    points, pairs, native, compare = {}, {}, {}, {}
    for key, z in maps.items():
        points[key] = {k: summary(z, ref, v) for k, v in areas.items()}
        pairs[key] = {k: summary(h4(z), h4(ref), v, True) for k, v in edges.items()}
        native[key] = cross(old, z, ref, o & r)
    for key, z in maps.items():
        if key == "dual":
            continue
        compare[key] = {"delta": verdict(points["dual"], points[key])}
        for k, domain in areas.items():
            cell = cross(z, maps["dual"], ref, domain & r)
            require(cell["gain"]-cell["loss"] == points["dual"][k]["hit"] - points[key][k]["hit"],
                    "逐址得失错误")
            compare[key][k] = cell
    return dict(points=points, horizontal4=pairs, original_to_arm_O=native, opponent_to_dual=compare)


def test():
    for endian, scale in (("<", -2), (">", 2)):
        values = np.array([[0, -1, 2, 3], [4, 5, np.inf, 7], [8, 9, 10, 11]], dtype=float)
        raw = f"Pf\n4 3\n{scale}\n".encode() + values[::-1].astype(endian+"f4").tobytes()
        z = read_pf(io.BytesIO(raw), (4, 3), (1, 0, 2, 2))
        require(np.array_equal(z, [[FB/(OFFSET-1), FB/(OFFSET+2)],
                                   [FB/(OFFSET+5), np.nan]], equal_nan=True), "行序/偏移/比例")
        for broken in (raw[:-1], raw.replace(b"4 3", b"3 4"),
                       raw[:len(raw)-48]+np.full((3, 4), -210, dtype=endian+"f4").tobytes()):
            try:
                read_pf(io.BytesIO(broken), (4, 3), (1, 0, 2, 2))
            except ValueError:
                continue
            raise AssertionError("未拦截异常 PFM")

    alpha = np.array([.5, 1e-6, .499, 1., .6])
    dep = np.array([1., 1., 2., np.nan, -1.])
    require(np.array_equal(view(dep, alpha, True), [1000, np.nan, np.nan, np.nan, np.nan],
                           equal_nan=True), "主门")
    require(n(np.isfinite(view(dep, alpha, False))) == 2, "副门")
    ref = np.array([[100., 100, 100, 100, 120, 80, 110, 150, np.nan]])
    after = np.array([[100., 100, 100, 100, 90, 100, 100, np.nan, 900]])
    mask = np.ones_like(ref, dtype=bool)
    s = summary(after, ref, mask)
    require((s["R"], s["hit"], s["miss"], s["near"], s["far"]) == (8, 5, 1, 1, 1), "点分母")
    require(s["mae_mm"] == 60/7 and s["cap100_mm"] == 160/8, "未答封顶")
    h = summary(h4(after), h4(ref), mask[:, 4:], True)
    require((h["strong"], h["strong_miss"], h["opposite_or_flat"]) == (3, 1, 2), "横四")
    old = ref.copy()
    old[0, [1, 3, 4]] = np.nan
    before = ref.copy()
    before[0, [1, 2, 3]] = [np.nan, 130, 0]
    q = tabulate(ref, old, dict(dual=after, baseline=before))
    require(q["original_to_arm_O"]["dual"]["loss"] == 2, "原答得失")
    comp = q["opponent_to_dual"]["baseline"]
    require((comp["all"]["gain"], comp["all"]["loss"], comp["all"]["common"]) == (3, 3, 6),
            "交换和共同作答")
    z = np.array([[100., 100, 100]])
    a = np.array([[100., 100, 1000]])
    b = np.array([[80., 100, 200]])
    ans = tabulate(z, np.array([[np.nan, 100., np.nan]]), dict(dual=a, base=b))
    decision = ans["opponent_to_dual"]["base"]["delta"]
    require(decision["pass_cap100_mm"] and not decision["pass_mae_mm"], "封顶与无截尾分别判定")
    print("人工反例通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--root", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.test:
        require(not args.save, "人工不写文件")
        test()
    else:
        ref, old, readings = inputs(args.root)
        report = dict(study="R407", matrix_order=["hit10", "near", "far", "miss"],
                      primary="alpha >= 0.5", secondary="alpha > 1e-6",
                      results={k: tabulate(ref, old, v) for k, v in readings.items()})
        body = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":"))+"\n"
        if args.save:
            with (HERE/"peer.json").open("x", encoding="utf8", newline="\n") as dest:
                dest.write(body)
            print(hashlib.sha256(body.encode()).hexdigest())
        else:
            print(body, end="")
