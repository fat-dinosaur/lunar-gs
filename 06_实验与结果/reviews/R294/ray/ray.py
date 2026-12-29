"""R294 独立射线核账。只取 POLAR T11 的 A、B 双目，不读参考或作者的预测。"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[2] / "records" / "E042"
VIEWS = ("A_30", "A_270", "B_30", "B_270")
H, W = 1216, 1936
SIZE = (6 * 64, W)
UNTIL = np.iinfo(np.int32).max
LUT = np.sqrt(np.arange(4096, dtype=np.float64) / 4095)
ROWS = np.full(H, -1, np.int32)
for k in range(6):
    ROWS[96 + k * 192:160 + k * 192] = np.arange(64 * k, 64 * (k + 1))


def checked(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"版本不符 {path.name}")
    return path


def add(st, key, mask):
    st[key] = st.get(key, 0) + int(np.count_nonzero(mask))


def closest(st, key, x):
    if x.size:
        st[key] = min(float(np.min(np.abs(x))), st.get(key, float("inf")))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


class Front:
    """同一目标格以正轴深排序，等深按源行列次序。每批可含多次同格投送。"""

    def __init__(self, size):
        self.z = np.full(size, np.inf)
        self.id = np.full(size, UNTIL, np.int32)
        self.count = np.zeros(size, np.int32)
        self.top = np.zeros(size, np.int32)
        self.border = {}

    def mark(self, key, j, src, z, mask):
        # 只作事后记账，不改变 visit 中的供给和选择。
        events = self.border.setdefault(key, [])
        for i in np.flatnonzero(mask):
            events.append((int(j[i]), int(src[i]), float(z[i])))

    def impact(self, events):
        """额外删掉这一类投送，重算赢家是否改变及是否仍有其他来源。"""
        affected = {}
        for j, src, z in events:
            hits, top, lose = affected.get(j, (0, 0, False))
            affected[j] = (hits + 1, top + int(z == self.z[j]), lose or src == self.id[j])
        changed_id = 0
        changed_z = 0
        empty = 0
        for j, (hits, top, lose) in affected.items():
            changed_id += int(lose)
            changed_z += int(top == self.top[j] and hits < self.count[j])
            empty += int(hits == self.count[j])
        out = dict(hits=len(events), occupied=len(affected), winner_removed=changed_id,
                   depth_changed_survivors=changed_z, lost=empty)
        if events:
            j, src, _ = next((e for e in events if affected[e[0]][2] and self.id[e[0]] == e[1]), events[0])
            v, u = divmod(j, W)
            out.update(example_source_xy=[src % W, src // W],
                       example_target_xy=[u, 96 + v // 64 * 192 + v % 64],
                       example_winner=bool(self.id[j] == src))
        return out

    def visit(self, j, z, src):
        assert np.all(np.isfinite(z) & (z > 0))
        np.add.at(self.count, j, 1)
        reset = j[z < self.z[j]]
        self.id[reset] = UNTIL
        self.top[reset] = 0
        np.minimum.at(self.z, j, z)
        tied = z == self.z[j]
        np.add.at(self.top, j[tied], 1)
        np.minimum.at(self.id, j[tied], src[tied])

    def export(self, method, fb, stats, cache):
        ok = np.isfinite(self.z)
        assert np.array_equal(ok, self.id != UNTIL)
        assert np.array_equal(ok, self.count > 0)
        assert np.all((self.top > 0) == ok) and np.all(self.top <= self.count)
        result = {method: np.where(ok, fb / self.z, np.nan),
                  "winner" + method: np.where(ok, self.id, -1),
                  "count" + method: self.count,
                  "ties" + method: self.top}
        cache.update({name: x.reshape(SIZE) for name, x in result.items()})
        stats[method] = dict(hits=int(self.count.sum()), occupied=int(ok.sum()),
                             conflicts=int((self.count > 1).sum()),
                             max_hits=int(self.count.max()), tied_front=int((self.top > 1).sum()),
                             removal={key: self.impact(group) for key, group in self.border.items()},
                             sha256={name: digest(x) for name, x in result.items()})


def source(tile, start, st):
    # 离散视差的 16 倍。无效元素不填，3×3 任意一个 NaN 都淘汰。
    all9 = np.lib.stride_tricks.sliding_window_view(tile, (3, 3))
    maximum = all9.max(axis=(2, 3))
    minimum = all9.min(axis=(2, 3))
    add(st, "complete", np.isfinite(maximum))
    row, col = np.nonzero(maximum - minimum <= 2)
    samples = (all9[row, col].astype(float) * 16)
    assert np.all(samples == np.rint(samples))
    # a 和 b 是 192 倍的斜率。h=a=b=0 绝不产生有效平面。
    a = (samples[:, :, 2] - samples[:, :, 0]).sum(axis=1)
    b = (samples[:, 2, :] - samples[:, 0, :]).sum(axis=1)
    d = samples[:, 1, 1] / 16
    return col + 1, start + 1 + row, d, a, b


def ncc(x, y, d, images, st):
    left, right, vl, vr = images
    xr = (x - d).astype(np.float64)
    ix = np.floor(xr).astype(np.int32)
    frac = xr - ix
    ok = ((x >= 3) & (x + 3 < W) & (y >= 3) & (y + 3 < H) &
          (ix >= 3) & (ix + 3 + (frac != 0) < W))
    idx = np.flatnonzero(ok)
    l = np.empty((len(idx), 49))
    r = np.empty_like(l)
    valid = np.ones(len(idx), bool)
    u, v, u0, f = x[idx], y[idx], ix[idx], frac[idx]
    for pos in range(49):
        yy, delta = v + pos // 7 - 3, pos % 7 - 3
        xl, x0 = u + delta, u0 + delta
        x1 = x0 + (f != 0)
        valid &= vl[yy, xl] & vr[yy, x0] & vr[yy, x1]
        l[:, pos] = LUT[left[yy, xl]]
        r[:, pos] = (1 - f) * LUT[right[yy, x0]] + f * LUT[right[yy, x1]]
    add(st, "ncc_support", valid)
    l -= l.mean(axis=1, keepdims=True)
    r -= r.mean(axis=1, keepdims=True)
    ll, rr = np.sum(l * l, axis=1), np.sum(r * r, axis=1)
    valid &= (ll >= 49 * 0.005**2) & (rr >= 49 * 0.005**2)
    add(st, "ncc_texture", valid)
    rho = np.divide(np.sum(l * r, axis=1), np.sqrt(ll * rr),
                    out=np.zeros_like(ll), where=valid)
    closest(st, "min_abs_ncc_minus_080", rho[valid] - 0.8)
    ok[idx] = valid & (rho >= 0.8)
    add(st, "ncc_pass", ok)
    add(st, "ncc_pass_at_last_sample", ok & ((x + 3 == W - 1) | (y + 3 == H - 1)))
    return ok


class Camera:
    def __init__(self, K, baseline, s_to_o):
        self.fx, self.fy = K[0, 0], K[1, 1]
        self.cx, self.cy = K[0, 2], K[1, 2]
        self.fb = self.fx * baseline
        self.R = s_to_o[:3, :3]
        self.center = s_to_o[:3, 3]
        assert np.max(np.abs(self.R.T @ self.R - np.eye(3))) < 2e-14

    def forward(self, u, v, d):
        # O 中的公制点 -> S 中的公制点 -> S 像素
        depth = self.fb / d
        src = np.stack([(u - self.cx) / self.fx * depth,
                        (v - self.cy) / self.fy * depth, depth], axis=-1)
        tgt = (src - self.center) @ self.R
        z = tgt[..., 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.fx * tgt[..., 0] / z + self.cx,
                    self.fy * tgt[..., 1] / z + self.cy, z)

    def normal(self, x, y, d, a, b):
        # 乘 192 使同一源平面的常量项 h 精确一致。方程为 n·X_O=192 fB。
        h = 192 * d - a * x - b * y
        return np.column_stack([a * self.fx, b * self.fy, h + a * self.cx + b * self.cy])

    def intersect(self, u, v, normal, x, y):
        # S 整数格的光线为 C + z*ray，z 恰为 S 正轴深而非欧氏距离。
        direction = np.column_stack([(u - self.cx) / self.fx,
                                     (v - self.cy) / self.fy, np.ones(u.size)])
        ray = direction @ self.R.T
        num = self.fb * 192 - np.sum(normal * self.center, axis=1)
        den = np.sum(normal * ray, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            zs = num / den
            p = self.center + zs[:, None] * ray
            du = self.cx + self.fx * p[:, 0] / p[:, 2] - x
            dv = self.cy + self.fy * p[:, 1] / p[:, 2] - y
            d = self.fb / zs
        positive = np.isfinite(zs) & (zs > 0) & (p[:, 2] > 0)
        return zs, positive, d, du * du + dv * dv


def landing(u, v):
    return np.floor(u + 0.5).astype(np.int64), np.floor(v + 0.5).astype(np.int64)


def box_ok(width, height):
    return (width <= 12) & (height <= 12)


def domain(d):
    return (d >= 64) & (d <= 367)


def addresses(u, v):
    return ROWS[v] * W + u


def transfer(cam, patches, good, fronts, st):
    x, y, d, a, b = patches
    add(st, "stable", np.ones(len(x), bool))
    src = y * W + x
    dx = np.array([-1, 1, -1, 1])
    dy = np.array([-1, -1, 1, 1])
    disparity = d[:, None] + (a[:, None] * dx + b[:, None] * dy) / 192
    assert np.all(disparity > 0)
    U, V, Z = cam.forward(x[:, None] + dx, y[:, None] + dy, disparity)
    front = np.all(Z > 0, axis=1)
    width, height = np.ptp(U, axis=1), np.ptp(V, axis=1)
    fit = front & box_ok(width, height)
    for method, mask in (("N", good), ("W", np.ones(len(x), bool))):
        add(st, method + "_behind", mask & ~front)
        add(st, method + "_wide", mask & front & ~fit)
        add(st, method + "_fit", mask & fit)
    closest(st, "min_abs_extent_minus_12", np.maximum(width, height)[front] - 12)

    # P 是点投送，先取最近像元，再在同址保留正深度最小的一点。
    uc, vc, zc = cam.forward(x, y, d)
    with np.errstate(divide="ignore"):
        center_ok = (zc > 0) & domain(cam.fb / zc)
    points = np.flatnonzero(good & center_ok)
    px, py = landing(uc[points], vc[points])
    valid = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    points = points[valid]
    px, py = px[valid], py[valid]
    keep = ROWS[py] >= 0
    points = points[keep]
    addr = addresses(px[keep], py[keep])
    fronts["P"].visit(addr, zc[points], src[points])
    edge = (x + 3 == W - 1) | (y + 3 == H - 1)
    fronts["P"].mark("require_fit", addr, src[points], zc[points], ~fit[points])
    fronts["P"].mark("reject_last_integer", addr, src[points], zc[points], edge[points])
    add(st, "P_hits_no_box", ~fit[points])
    closest(st, "P_half_u", uc[points] - px[keep] + 0.5)
    closest(st, "P_half_v", vc[points] - py[keep] + 0.5)
    closest(st, "P_half_u", uc[points] - px[keep] - 0.5)
    closest(st, "P_half_v", vc[points] - py[keep] - 0.5)

    # 全域矩形内的每个整数格都须过逐射线检查，不以中心投影半径近似。
    lo = np.flatnonzero(fit)
    u0 = np.clip(np.ceil(U[lo].min(axis=1)), 0, W).astype(np.int32)
    v0 = np.clip(np.ceil(V[lo].min(axis=1)), 0, H).astype(np.int32)
    w = np.clip(np.floor(U[lo].max(axis=1)) + 1, 0, W).astype(np.int32) - u0
    h = np.clip(np.floor(V[lo].max(axis=1)) + 1, 0, H).astype(np.int32) - v0
    assert np.all((w >= 0) & (h >= 0) & (w <= 13) & (h <= 13))
    # 按包围盒包含整数格数分组，限制内存，不丢跨行带边界的源。
    normals = cam.normal(*patches)
    ends = np.cumsum(w * h)
    if not len(ends):
        return
    base = 0
    for left in range(0, int(ends[-1]), 65536):
        idx = np.arange(left, min(int(ends[-1]), left + 65536))
        tile = np.searchsorted(ends, idx, side="right")
        dr, dc = np.divmod(idx - (ends[tile] - w[tile] * h[tile]), w[tile])
        uu, vv = u0[tile] + dc, v0[tile] + dr
        strip = ROWS[vv] >= 0
        ii = lo[tile[strip]]
        uu, vv = uu[strip], vv[strip]
        zs, positive, ds, r2 = cam.intersect(uu, vv, normals[ii], x[ii], y[ii])
        in_range = positive & domain(ds)
        accepted = in_range & (r2 <= 1)
        add(st, "W_rectangle_hits", strip)
        add(st, "W_nonpositive", ~positive)
        add(st, "W_out_of_range_within_circle", positive & ~domain(ds) & (r2 <= 1))
        add(st, "W_center_differs", accepted & ~center_ok[ii])
        add(st, "N_center_differs", accepted & good[ii] & ~center_ok[ii])
        add(st, "N_hits_last_sample",
            accepted & good[ii] & ((x[ii] + 3 == W - 1) | (y[ii] + 3 == H - 1)))
        closest(st, "W_min_abs_r2_minus_1", r2[in_range] - 1)
        closest(st, "W_min_abs_64", ds[positive & (r2 <= 1)] - 64)
        closest(st, "W_min_abs_367", ds[positive & (r2 <= 1)] - 367)
        for method, use in (("W", accepted), ("N", accepted & good[ii])):
            cell = addresses(uu[use], vv[use])
            sender = ii[use]
            fronts[method].visit(cell, zs[use], src[sender])
            fronts[method].mark("require_center_range", cell, src[sender], zs[use], ~center_ok[sender])
            if method == "N":
                fronts[method].mark("reject_last_integer", cell, src[sender], zs[use], edge[sender])
        base += len(idx)
    assert base == ends[-1]


def run(view, inputs, out, records):
    pred, poses = records
    receiver, angle = view.split("_")
    source_name = ("A_" if receiver == "B" else "B_") + angle
    transform = np.asarray(poses["B"][str(300 - int(angle))]["transform"])
    s_to_o = transform if receiver == "A" else np.linalg.inv(transform)
    item = pred["views"][source_name]
    with np.load(checked(inputs / "inputs" / (source_name + ".npz"), item["input_sha256"])) as f:
        assert np.array_equal(pred["K"], f["K"]) and pred["baseline_m"] == f["baseline_m"]
        cam = Camera(f["K"], float(f["baseline_m"]), s_to_o)
        images = tuple(f[k] for k in ("left", "right", "valid_left", "valid_right"))
    with np.load(checked(inputs / "predictions" / (source_name + ".npz"),
                         item["prediction_sha256"])) as f:
        disp = f["disparity_px"]
    assert all(a.shape == (H, W) for a in (*images, disp))
    assert images[0].max() < len(LUT) and images[1].max() < len(LUT)
    assert np.count_nonzero(images[2]) == item["valid_left"]
    assert np.count_nonzero(images[3]) == item["valid_right"]
    fronts = {name: Front(np.prod(SIZE)) for name in "NPW"}
    st = dict(source=source_name, pose_light=300 - int(angle),
              finite=int(np.isfinite(disp).sum()))
    for start in range(0, H - 2, 12):
        patches = source(disp[start:start + 14], start, st)
        good = ncc(*patches[:3], images, st)
        transfer(cam, patches, good, fronts, st)
    cache = {}
    for name in "NPW":
        fronts[name].export(name, cam.fb, st, cache)
    assert np.all(cache["countN"] <= cache["countW"])
    np.savez(out / (view + ".npz"), **cache)
    return st


def self_test():
    assert ROWS[95] == ROWS[160] == -1 and ROWS[96] == 0 and ROWS[159] == 63
    assert ROWS[96 + 192 * 5 + 63] == 383
    f = Front(3)
    f.visit(np.array([2, 2]), np.array([7., 3.]), np.array([4, 8]))
    f.visit(np.array([2, 2]), np.array([4., 3.]), np.array([1, 6]))
    assert (f.id[2], f.z[2], f.count[2], f.top[2]) == (6, 3., 4, 2)
    one = f.impact([(2, 6, 3.)])
    both = f.impact([(2, 6, 3.), (2, 8, 3.)])
    assert one["winner_removed"] == 1 and not one["depth_changed_survivors"]
    assert both["depth_changed_survivors"] == 1 and not both["lost"]
    f.visit(np.array([2]), np.array([2.]), np.array([12]))
    assert (f.id[2], f.z[2], f.count[2], f.top[2]) == (12, 2., 5, 1)
    u, v = landing(np.array([10.1, 9.51, 10.5]), np.full(3, 70.5))
    assert u.tolist() == [10, 10, 11] and v.tolist() == [71, 71, 71]
    g = Front(12)
    g.visit(u, np.array([7., 3., 2.]), np.arange(3))
    assert g.id[10] == 1 and g.id[11] == 2
    assert box_ok(12., 1.) and not box_ok(np.nextafter(12., np.inf), 2.)
    assert domain(64) and domain(367) and not domain(np.nextafter(367., np.inf))
    cam = Camera(np.diag([1024., 1024., 1.]), 0.25, np.eye(4))
    vals = [np.full(3, a) for a in [20., 30., 128., 48., 0.]]
    zs, positive, ds, r2 = cam.intersect(np.array([20., 21., 21.]), np.array([30., 30., 31.]),
                                         cam.normal(*vals), *vals[:2])
    assert positive.all() and np.allclose(ds, [128, 128.25, 128.25], atol=1e-12, rtol=0)
    assert np.allclose(r2, [0., 1., 2.], atol=1e-12, rtol=0)
    assert (r2 <= 1).tolist() == [True, True, False]
    # 同一倾斜平面的邻格给出的 192 倍法向量须完全相同。
    vals[0] += 1
    vals[2] += 0.25
    normal = cam.normal(*vals)
    vals[0] -= 1
    vals[2] -= 0.25
    assert np.array_equal(normal, cam.normal(*vals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--view", choices=VIEWS)
    args = parser.parse_args()
    self_test()
    if not args.run:
        print("synthetic checks passed")
        return
    if not args.out:
        parser.error("--out required")
    args.out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(checked(REC / filename, h).read_text(encoding="utf-8-sig"))
               for filename, h in (
                   ("predictions.json", "9f772fe01dcba22b5c5acb1c9a2229905c0a6177a1e7101d817e24ec07b7df0a"),
                   ("poses.json", "cd051b7c8348f65cd32e817e999a22b27f1a94d14030e7d0b9fb8658982a0bf1"))]
    report = {}
    for view in ([args.view] if args.view else VIEWS):
        stats = run(view, args.run, args.out, records)
        report[view] = stats
        print(view, [(m, stats[m]["hits"], stats[m]["occupied"]) for m in "NPW"], flush=True)
    (args.out / ((args.view or "ray") + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
