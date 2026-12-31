"""R397 纯人工夹具。只用人工 Index 和人工三维核检验建议的索引修复。"""
import json
import evidence as e
from evidence import np
from field import Rig
import insert78_cache as cache


def packed(pixel, rank, length, width):
    """候选修复原型。哨兵也必须装得下；检查在乘法之前完成。"""
    n, w = int(length), int(width)
    if n < 1 or w < 1 or n*w >= 2**63:
        raise OverflowError("key space")
    p, r = np.asarray(pixel), np.asarray(rank)
    if p.dtype.kind not in "iu" or r.dtype.kind not in "iu":
        raise TypeError("integer coordinates only")
    if (p < 0).any() or (p >= n).any() or (r < 0).any() or (r >= w).any():
        raise ValueError("key range")
    return p.astype(np.int64, copy=False)*np.int64(w)+r.astype(np.int64, copy=False)


def fixed(index, pixel, z):
    width = index.depth.size+1
    rank = np.searchsorted(index.depth, z, side="right")
    key = packed(pixel, rank, len(index.end), width)
    slot = np.searchsorted(index.key, key)
    hit = index.key[slot]//width == pixel
    return (np.where(hit, index.trans[slot], index.end[pixel]),
            np.where(hit, index.suffix[slot], index.bg))


def reject(fn, kind):
    try:
        fn()
    except kind:
        return
    raise AssertionError("guard did not reject")


def arithmetic():
    # 单射线两层，旧黑层在后。另一个像素有事件，避免错键恰好找到相同像素。
    # 46341×46341 超出 int32；宽度和像素编号的和已达到最小整数值。
    width = 46341
    p = np.array([46341], dtype=np.int32)
    depth = np.full(width-1, 2.)
    truth = int(p[0])*width
    end = np.ones(46342)
    end[-1] = .25
    end[0] = .25
    idx = cache.Index(None, depth, np.array([0, truth, len(end)*width], np.int64),
                      np.ones(3), np.zeros(3), end, None, 0.)
    z = np.array([1.])
    t, b = idx.query(p, z)
    u, c = fixed(idx, p, z)
    bad, good = float((t*.5*(1-b))[0]), float((u*.5*(1-c))[0])
    e.need(bad == .125 and good == .5, "two layers")
    # 同一错误键在没有其他像素先占槽时会“碰对”，不能用一例过门推断键正确。
    one_end = end.copy()
    one_end[0] = 1.
    alias = cache.Index(None, depth, idx.key[1:], idx.trans[1:], idx.suffix[1:], one_end, None, 0.)
    e.need(float(alias.query(p, z)[0][0]) == 1., "accidental first hit")
    for w in (1, 2, 46341, 13581, 1000001):
        last = (2**31-1)//w
        for value in (0, last, last+1, 2**32//w+5):
            for dtype in (np.int64, np.uint64):
                a = np.array([value], dtype=dtype)
                r = np.array([w-1], dtype=np.int32)
                e.need(int(packed(a, r, value+1, w)[0]) == value*w+w-1, "value")
    reject(lambda: packed([0], [0], 2**62, 2), OverflowError)
    reject(lambda: packed([-1], [0], 4, 2), ValueError)
    reject(lambda: packed([4], [0], 4, 2), ValueError)
    reject(lambda: packed([1], [2], 4, 2), ValueError)
    reject(lambda: packed([1.], [1], 4, 2), TypeError)
    return dict(key=truth, wrapped=int((p*width)[0]), wrong=bad, corrected=good,
                wrapped_but_accidentally_correct=True)


def fixture():
    k = Rig(401, 200, 128., 128., 200., 100., .125)
    n = 13580
    def blank(m):
        return dict(xyz=np.tile([-20., 0., 4.], (m, 1)).astype("f4"),
                    scale=np.full((m, 3), 1/128, "f4"),
                    quat=np.tile([1., 0., 0., 0.], (m, 1)).astype("f4"),
                    alpha=np.full(m, .75, "f4"), gray=np.full(m, .25, "f4"),
                    id=np.arange(m, dtype=np.int64), parent=np.full(m, -1), born=np.zeros(m, int))
    state = blank(n)
    # 右眼 (131,194)，p=158125。另 13579 核在屏幕外，只有一个旧事件在此。
    state["xyz"][0] = [.125-69*2/128, 94*2/128, 2.]
    idx = cache.build(k, state, bg=0.)
    e.need(idx.key.dtype == np.int64 and (np.diff(idx.key) > 0).all(), "build")
    old = idx.image[1, 194, 131]
    probe = np.array([158124, 158125, 158126], np.int32)
    ref = fixed(idx, probe, np.ones(3))
    narrow = idx.query(probe, np.ones(3))
    e.need(narrow[0][0] == ref[0][0] and narrow[0][1] != ref[0][1], "cutover")
    for z in (1., 2., 3.):
        for count in (1, 3, 48):
            p = np.broadcast_to(probe, (count, 3))
            q = np.full((count, 1), z)
            for mode in (np.int32, np.int64):
                t, b = fixed(idx, p.astype(mode), q)
                expects = idx.query(p.astype(np.int64), q)
                e.need(np.array_equal(t, expects[0]) and np.array_equal(b, expects[1]), "lookup")
                if z >= 2.:
                    e.need(t[0, 1] == .25 and b[0, 1] == 0., "old first")
    new = blank(1)
    new["id"][0], new["parent"][0], new["born"][0] = n, -1, 1
    new["xyz"][0] = [.125-69/128, 94/128, 1.]
    new["alpha"][0], new["gray"][0] = .5, 1.
    full = {t: np.concatenate((state[t], new[t])) for t in e.KEYS}
    import physical
    frame, _, _ = physical.full(k, full, n)
    pixel = frame[1, 194, 131]
    b = old+.5*narrow[0][1]*(1-narrow[1][1])
    a = old+.5*ref[0][1]*(1-ref[1][1])
    e.need(old == .1875 and pixel == a == .59375 and b == .3125, "physical oracle")
    # 原生窗口也入测，对比窄索引和带前置检查的索引。
    class Lookup:
        cam = k

        def __init__(self, repair):
            self.repair = repair

        def query(self, p, z):
            return fixed(idx, p, z) if self.repair else idx.query(p.astype(np.int32), z)

    gaps = []
    for repair in (False, True):
        p, g, x, tail = cache.windows(Lookup(repair), new)
        use = g > 0
        predicted = idx.image.copy()
        predicted.ravel()[p[use]] += .5*x[use]*(1-tail[use])
        gaps.append(float(np.abs(predicted-frame).max()))
    e.need(gaps[0] > 1.e-7 and gaps[1] <= 1.e-7, "original tolerance")
    return dict(old=float(old), physical=float(pixel), narrow=float(b), wide=float(a),
                full_canvas_max_abs=gaps, crossing=probe.tolist())


if __name__ == "__main__":
    print(json.dumps(dict(two_layers=arithmetic(), physical=fixture()), indent=2))
