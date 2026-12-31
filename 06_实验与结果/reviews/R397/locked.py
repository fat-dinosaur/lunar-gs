"""只查锁已点名的几何与原材料，不调用提名、拟合、选择、官方复核或验证。"""
from types import SimpleNamespace

import evidence as e
from evidence import np


def requested(d):
    wanted = {}
    for role in e.ARMS:
        for row in e.load(d.lock/role/"trace.json"):
            for key in ("slot", "far_slot"):
                j = row.get(key)
                if j is not None:
                    wanted.setdefault(row["anchor"], set()).add(j)
    return wanted


def packed_mask(d, tile):
    """保留原批次所覆盖的像素，避免改变错误键查到的下一条事件。只投影已封存的几何。"""
    from propose78 import project
    mask = np.zeros_like(d.base, dtype=bool)
    mask.flat[0] = True
    for j in tile["anchors"]:
        geom = e.arrays(d.lock/f"bank/{j:03d}.npz", e.KEYS[:3])
        if len(geom["xyz"]) == 0:
            continue
        u, s = project(d.k, geom)
        offset = 4*np.sqrt(np.diagonal(s, axis1=2, axis2=3))
        start = np.maximum(0, np.floor((u-offset).min(0)-1).astype(np.int64))
        stop = np.ceil((u+offset).max(0)+2).astype(np.int64)
        for i in (0, 1):
            x, y = start[i]
            x1, y1 = stop[i]
            mask[i, y:y1, x:x1] = True
    e.need(int(mask.sum()) == tile["pixels"], "batch pixels")
    return mask.ravel()


def residual(d):
    with np.load(d.photo, allow_pickle=False) as f:
        sl = np.s_[408:793, 326:1607]
        raw = np.stack([f[t][sl] for t in ("left", "right")])
        valid = np.stack([f[t][sl] for t in ("valid_left", "valid_right")])
    photo = np.sqrt(raw.astype("f4")/4095.).astype(float)
    e.need(valid.dtype == bool and photo.shape == d.base.shape, "photo")
    return valid.ravel(), (photo-d.base).ravel()


def interval(r, t, b, a, c):
    """不解新材料。真层序上用原系数的梯度给出任意可行材料的增益上界。"""
    delta = t*a*(c-b)
    value = float(delta@(2*r-delta))
    residual = r-delta
    da = -2*float((t*b)@residual)
    db = 2*float(t@residual)
    tangent = value + max(0., .95*da, .95*(da+db))-a*(da+c*db)
    # 逐点物理范围界：真层序上在单像素能纠正的亮/暗残差都有上限。
    room = np.where(r > 0., .95*t*(1-b), .95*t*b)
    rem = np.maximum(0., abs(r)-room)
    upper = min(tangent, float(r@r-rem@rem))
    # 连续最优点经灰度内缩和 float32 存储后可能损失的上界。
    eps = .000201
    rounding = float(2*eps*t@(abs(r)+t))
    # 若此点来自原三角形最优材料，其 b 偏导不可能在舍入盒内仍指向可动方向。
    radius = float(2*eps*(t@t))+1.e-9
    impossible = a >= 1.e-5 and ((db > radius and c < .999799) or
                                (db < -radius and c > .000201))
    return dict(fixed=value, upper=upper, rounding=rounding, db=db, radius=radius,
                incompatible=bool(impossible))


def probe(d, index, geom, material, valid, residual, slot):
    import insert78_cache as cache
    class Capture:
        cam = d.k

        def query(self, p, z):
            self.z = z
            self.old = index.query(p, z)
            # 同一锁定查询的无回绕对照。只改变乘法的整数宽度。
            self.wide = index.query(p.astype(np.int64), z)
            return self.old

    query = Capture()
    p, g, _, _ = cache.windows(query, geom)
    use = g > 0
    z = float(geom["xyz"][0, 2])
    ids = p[use]
    geo = g[use]
    gain, a, c = map(float, material)
    width = len(index.depth)+1
    rank = int(np.searchsorted(index.depth, z, side="right"))
    narrow = ids*width
    wide = ids.astype(np.int64)*width
    wrong = narrow != wide
    fit = valid[ids] & ((ids//d.k.width % d.k.height) % 2 == 0)
    r = residual[ids][fit]
    atoms = []
    tb = []
    for t, b in (query.old, query.wide):
        t, b = t[use], b[use]
        x = t*geo
        atom = SimpleNamespace(pixel=ids, delta=x*a*(c-b), opacity=geo*a, z=z)
        atoms.append(atom)
        tb.append((t, b))
    t0, b0 = tb[0]
    t1, b1 = tb[1]
    changed = (t0 != t1) | (b0 != b1)
    badslot = np.searchsorted(index.key, narrow.astype(np.int64)+rank)
    found = index.key[badslot]//width == ids
    same_depth = int(np.count_nonzero(index.depth == z))
    stats = interval(r, (t1*geo)[fit], b1[fit], a, c)
    oldscore = float(((2*r-atoms[0].delta[fit])*atoms[0].delta[fit]).sum())
    e.need(abs(oldscore-gain) < 1.e-8, "recorded gain")
    stats.update(slot=slot, a=a, c=c, z=z, recorded=gain, gain_gap=abs(oldscore-gain),
                 qcount=len(ids), wrap=int(wrong.sum()), affected=int(changed.sum()),
                 fit_changed=int((changed & fit).sum()), false_found=int((wrong & found).sum()),
                 changed_safe=int((~wrong & changed).sum()), equal_z_old=same_depth,
                 pixel_type=ids.dtype.name, max_single=float(abs(atoms[0].delta-atoms[1].delta).max()))
    return atoms, stats, (ids, geo, t0, b0, t1, b1, wide, narrow, rank)


def run(d):
    import tile79
    import insert78 as alg
    targets = requested(d)
    valid, err = residual(d)
    index = tile79.Streaming(d.k, d.old, e.check)
    index.settings(tile79.CAP, e.check)
    e.need(np.array_equal(index.image, d.base), "parent recomposition")
    schedule = e.load(d.lock/"anchors.json")["tiles"]
    folder = d.out/"locked"
    folder.mkdir()
    atoms, stats = {}, {}
    events = 0
    samples = {}
    for group, tile in enumerate(schedule):
        mask = packed_mask(d, tile)
        events += tile["events"]
        ix = index._index(mask)
        e.need(len(ix.key)-1 == tile["events"] and ix.key.dtype == np.int64 and
               (np.diff(ix.key) > 0).all(), "tile storage")
        for j in tile["anchors"]:
            if j not in targets:
                continue
            bank = e.arrays(d.lock/f"bank/{j:03d}.npz", (*e.KEYS[:3], "joint"))
            for slot in sorted(targets[j]):
                row = {k: bank[k][slot].copy()[None] for k in e.KEYS[:3]}
                val, rec, detail = probe(d, ix, row, bank["joint"][slot], valid, err, slot)
                ids, geo, t0, b0, t1, b1, wide, narrow, rank = detail
                e.need(mask[ids].all(), "incomplete tile")
                rec.update(anchor=j, batch=group)
                stats[f"{j}-{slot}"] = rec
                atoms[j, slot] = val
                if j == 114:
                    at = np.flatnonzero(ids == 306*d.k.width+865)
                    if at.size:
                        m = at.item()
                        samples[str(slot)] = dict(pixel=int(ids[m]), rank=rank, product=int(wide[m]),
                                                  wrapped=int(narrow[m]), g=float(geo[m]),
                                                  T0=float(t0[m]), B0=float(b0[m]),
                                                  T1=float(t1[m]), B1=float(b1[m]))
        del ix
        print("batch", group, len(atoms), e.check(), flush=True)
    roles = {}
    for role in e.ARMS:
        state, rows, sealed = d.fixed(role)
        out = []
        for mode in (0, 1):
            items = [atoms[row["anchor"], row["slot"]][mode] for row in rows]
            pred = d.base.copy()
            if items:
                p, delta, _, _ = alg.changes(items)
                pred.ravel()[p] += delta
            out.append(pred)
        diff = abs(out[0]-sealed)
        roles[role] = dict(equal=bool(np.array_equal(out[0], sealed)),
                           different=int((diff > 0.).sum()), max_gap=float(diff.max()))
        print(role, roles[role], flush=True)
        np.savez(folder/(role+".npz"), original=out[0], wide=out[1])
    e.put(folder/"summary.json", dict(roles=roles, samples=samples, queries=stats, events=events,
                                      unique=index.events, resource=e.check()))


if __name__ == "__main__":
    run(e.open_data())
