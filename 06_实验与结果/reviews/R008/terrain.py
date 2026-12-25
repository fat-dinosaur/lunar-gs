"""在 A 的零基原生地址上求双线性曲面与月心射线交点。只读开发区目标像元。"""
from collections import Counter
import re
from inputs import np, require, sha


def map_frame(axis, radius, phi, shear):
    # 按 PDS3 中心坐标，从中心附近的候选地址找零面在固定中心域 [12,51]² 的点。
    scale = 2.0000000000006 / 1737400
    dx = scale / np.cos(np.deg2rad(1))
    u = axis[2]
    col = round(2374376.5 + (np.arctan2(u[1], u[0])-np.pi)/dx)
    row = round(18747.5 - np.arcsin(u[2])/scale)
    rr, cc = np.mgrid[row-12:row+13, col-12:col+13].reshape(2, -1)
    lon, lat = np.pi + (cc-2374376.5)*dx, (18747.5-rr)*scale
    direction = axis @ np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    east, south, up = direction
    vec = np.array([np.cos(phi)*east + np.sin(phi)*south,
                    np.cos(phi)*south - np.sin(phi)*east]) / (up*.6)
    base = 31.5 + radius*vec
    step = vec.copy()
    step[1] += shear/.6
    keep = np.all((base >= 12) & (base <= 51), axis=0)
    require(not np.any(keep & ((abs(rr-row) == 12) | (abs(cc-col) == 12))), "候选地址域不足")
    return np.column_stack([rr, cc])[keep], base[:, keep], step[:, keep], up[keep]


def samples(folder, rc):
    require(np.all((abs(rc[:, 0]-8537) < 85) & (abs(rc[:, 1]-1528) < 85)), "超出开发区")
    out = []
    for suffix, header_size, dtype in (("E008N0234", 8444, "<f4"), ("CONF", 6333, "u1")):
        with (folder / f"NAC_DTM_APOLLO11_{suffix}.IMG").open("rb") as f:
            header = f.read(header_size).decode("ascii")
            fields = dict(re.findall(r"(?m)^\s*(\^?\w+)\s*=\s*(\S+)", header))
            require((int(fields["^IMAGE"])-1)*int(fields["RECORD_BYTES"]) == header_size
                    and int(fields["LINE_SAMPLES"]) == 2111 and float(fields["MAP_SCALE"]) == 2.0000000000006
                    and float(fields["LINE_PROJECTION_OFFSET"]) == 18747.5
                    and float(fields["SAMPLE_PROJECTION_OFFSET"]) == 2374376.5
                    and float(fields["CENTER_LATITUDE"]) == 1 and float(fields["CENTER_LONGITUDE"]) == 180
                    and float(fields["A_AXIS_RADIUS"]) == 1737.4 and float(fields.get("OFFSET", 0)) == 0
                    and float(fields.get("SCALING_FACTOR", 1)) == 1, "A 头部约定变化")
            width = np.dtype(dtype).itemsize
            data = []
            for row, col in rc:
                f.seek(int(header_size + (row*2111 + col)*width))
                data.append(f.read(width))
        out.append(np.frombuffer(b"".join(data), dtype=dtype))
    return out


def intersect(z, base, step, up, radius):
    """分段求根。一个格室内双线性式沿射线至多为二次，越界、空角、多解均不填。"""
    n = len(up)
    roots = np.full(n, np.nan)
    ambiguous = 0
    for k in range(n):
        p, d = base[:, k], step[:, k]
        cuts = [-12., 12.]
        for start, delta in zip(p, d):
            if delta:
                x = (round(start)-start)/delta
                if -12 < x < 12:
                    cuts.append(x)
        cuts.sort()
        found = []
        for l, r in zip(cuts[:-1], cuts[1:]):
            if l == r:
                continue
            j, i = np.floor(p + .5*(l+r)*d).astype(int)
            a, b, c, h = z[i:i+2, j:j+2].ravel()
            if not np.isfinite(a+b+c+h):
                continue
            x, y = p - [j, i]
            dx, dy = d
            xy = a-b-c+h
            C = a + (b-a)*x + (c-a)*y + xy*x*y
            B = (b-a)*dx + (c-a)*dy + xy*(x*dy+y*dx)-1
            A = xy*dx*dy
            require(abs(B+2*A*l) > .8 and abs(B+2*A*r) > .8 and B < 0, "非单调射线")
            disc = B*B-4*A*C
            if disc < 0:
                continue
            value = 2*C/(-B+np.sqrt(disc))
            pos = p + value*d
            if (l-1e-10 <= value <= r+1e-10 and np.all((pos >= 12) & (pos <= 51))
                    and np.array_equal(np.floor(pos), [j, i])):
                found.append(value)
        if len(found) == 1:
            roots[k] = found[0]
        elif found:
            ambiguous += 1
    require(not ambiguous, "多重交点")
    return (radius + roots)/up - 1737400


def links(rc):
    ids = {tuple(key): i for i, key in enumerate(rc)}
    require(len(ids) == len(rc), "地址重复")
    return [np.array([(k, ids[r+dr, c+dc]) for k, (r, c) in enumerate(rc)
                      if (r+dr, c+dc) in ids], dtype=int).reshape(-1, 2)
            for dr, dc in ((0, 1), (1, 0))]


def measure(error, mask, edges):
    point = error[mask]
    keep = [ij[mask[ij].all(axis=1)] for ij in edges]
    diffs = [np.abs(error[ij[:, 1]] - error[ij[:, 0]]) for ij in keep]
    all_edges = np.concatenate(diffs)
    npass = len(point) >= 30
    epass = npass and len(all_edges) >= 30
    return dict(n=len(point), east=len(diffs[0]), south=len(diffs[1]), edges=len(all_edges),
                bias_m=float(point.mean()) if npass else None,
                mae_m=float(abs(point).mean()) if npass else None,
                rmse_m=float(np.sqrt((point**2).mean())) if npass else None,
                east_m=float(diffs[0].mean()) if epass and len(diffs[0]) else None,
                south_m=float(diffs[1].mean()) if epass and len(diffs[1]) else None,
                edge_mae_m=float(all_edges.mean()) if epass else None)


def geometry(d, site, phi, shear):
    return map_frame(d.axes[d.cfg["sites"].index(site)], d.radius, phi, shear)


def score(d, site, pred, phi, shear, groups):
    rc, base, step, up = geometry(d, site, phi, shear)
    require(np.max(np.abs(step))*12 < .5, "射线可能穿过多个同轴边界")
    ref, code = samples(d.root / "local/a11", rc)
    good = np.isin(code, d.cfg["quality"])
    require(np.isfinite(ref[good]).all() and np.all(abs(ref[good]) < 10000), "A 合格点无效")
    edges = links(rc)
    height = {k: intersect(z, base, step, up, d.radius) for k, z in pred.items()}
    rows = []
    for group, names in groups.items():
        mask = good & np.logical_and.reduce([np.isfinite(height[k]) for k in names])
        for k in names:
            metrics = measure(height[k]-ref, mask, edges)
            rows.append(dict(site=site, group=group, method=k, target=len(rc), qualified=int(good.sum()),
                             predicted=int(np.isfinite(height[k]).sum()), **metrics))
    # 仅扰动相机方向，复用相同地址和参考，检查主比较对有限差分误差的敏感性。
    changes = []
    for shift in (-1e-5, 1e-5):
        other, b, s, u = geometry(d, site, phi+shift, shear)
        if not np.array_equal(rc, other):
            changes.append(dict(rad=shift, changed_addresses=True))
            continue
        v = [intersect(pred[k], b, s, u, d.radius) for k in ("init", "refined")]
        mask = good & np.isfinite(v).all(axis=0)
        x, y = [measure(h-ref, mask, edges) for h in v]
        changes.append(dict(rad=shift, n=x["n"], edges=x["edges"],
                            delta_m=None if x["edge_mae_m"] is None else y["edge_mae_m"]-x["edge_mae_m"]))
    detail = dict(target=len(rc), qualified=int(good.sum()), quality=dict(Counter(map(int, code))),
                  addresses=sha(rc.astype("<i4").tobytes()),
                  sample_hash=sha(ref.tobytes()+code.tobytes()), phi_probes=changes)
    return rows, detail
