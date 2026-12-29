"""R328 单个 64×64 块。不访问文件，不从相邻块取像素。"""
import math
import numpy as np
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
TRIALS = {"xp": (.4, 0.), "xm": (-.4, 0.), "yp": (0., .4), "one": (1., 0.)}
CORE = np.s_[16:48, 16:48]
W = np.outer(np.hanning(48), np.hanning(48))
FY, FX = np.meshgrid(np.fft.fftfreq(48), np.fft.fftfreq(48), indexing="ij")
BAND = (np.hypot(FX, FY) >= 1/16) & (np.hypot(FX, FY) <= 1/3)
FREQ = 2*np.pi*np.column_stack((FX[BAND], FY[BAND]))
GRID = np.arange(-6, 7)
YY, XX = np.meshgrid(GRID, GRID, indexing="ij")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def kernel(sigma):
    z = np.exp(-.5*(GRID/sigma)**2)
    return z/z.sum()


K08, K20 = kernel(.8), kernel(2.)


def bandpass(a):
    def smooth(w):
        return cv2.sepFilter2D(a, cv2.CV_64F, w, w, borderType=cv2.BORDER_REFLECT_101)
    return smooth(K08)-smooth(K20)


def texture(a):
    return np.sqrt(np.mean(bandpass(a)[CORE]**2))


def classify(value):
    return "low" if value < 8.19 else ("strong" if value >= 20.475 else "mid")


def inject(a, delta):
    """正位移意味着目标 B'(x)=B(x-d)。中心所需范围不触及移位外边。"""
    x, y = delta
    need(x*y == 0, "one axis at a time")
    shift, axis = (x, 1) if x else (y, 0)
    if shift == int(shift):
        # 端点常量延拓仅为存储占位。有效滤波/搜索都在内区。
        return a.take(np.clip(np.arange(64)-int(shift), 0, 63), axis=axis)
    offsets = np.arange(-3, 4)
    u = offsets+shift
    w = np.sinc(u)*np.sinc(u/3.)*(np.abs(u) < 3)
    w /= w.sum()
    kx, ky = (w, np.ones(1)) if axis == 1 else (np.ones(1), w)
    return cv2.sepFilter2D(a, cv2.CV_64F, kx, ky, borderType=cv2.BORDER_REFLECT_101)


def patches(a):
    v = np.abs(bandpass(np.arcsinh(a/64.)))
    return v[10:54, 10:54]


def sums(a):
    v = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return v[32:, 32:]+v[:-32, :-32]-v[:-32, 32:]-v[32:, :-32]


def scores(fixed, target):
    """每个整数位置独立去均值。常值窗根本不定义相关。"""
    t = fixed[6:38, 6:38].copy()
    t -= t.mean()
    energy = np.sum(t*t)
    # 在整个搜索区先减一个公共值，只为降低差分消去误差。
    z = target-target.mean()
    den = sums(z*z)-sums(z)**2/t.size
    good = (den > 1.e-14) & (energy > 1.e-14)
    win = np.lib.stride_tricks.sliding_window_view(z, t.shape)
    prod = np.einsum("abij,ij->ab", win, t)
    out = np.full_like(prod, -np.inf)
    out[good] = np.clip(prod[good]/np.sqrt(energy*den[good]), -1., 1.)
    return out


def axis_delta(a, b, c):
    """三点二次极大。退化、并列或不可算保留拒绝。"""
    if not (math.isfinite(a) and math.isfinite(c) and a < b and c < b):
        return None
    return .5*(a-c)/(a+c-2*b)


def peak(score):
    j, i = np.unravel_index(score.argmax(), score.shape)
    best = score[j, i]
    if not np.isfinite(best):
        return None, None, "constant", None, None
    anchor = np.array([i-6, j-6], dtype=float)
    if i in (0, 12) or j in (0, 12):
        return anchor, None, "edge", best, None
    dx = axis_delta(*score[j, i-1:i+2])
    dy = axis_delta(*score[j-1:j+2, i])
    if dx is None or dy is None:
        return anchor, None, "flat", best, None
    far = score[(XX-i+6)**2+(YY-j+6)**2 > 2.5**2].max()
    if not np.isfinite(far):
        return anchor, None, "far", best, None
    return anchor, anchor+[dx, dy], "ok", best, best-far


def estimate(a, b):
    """a,b 为两个带通特征块。先保留可算值，再施重复门。"""
    f, r = peak(scores(a, b)), peak(scores(b, a))
    base = dict(ix=None, iy=None, dx=None, dy=None, score=None, gap=None,
                closure=None, repeat=0)
    if f[0] is not None and r[0] is not None:
        base["ix"], base["iy"] = (f[0]-r[0])*.5
    for z in (f, r):
        if z[2] != "ok":
            return dict(base, reason=z[2])
    base["dx"], base["dy"] = (f[1]-r[1])*.5
    base["score"] = min(f[3], r[3])
    base["gap"] = min(f[4], r[4])
    base["closure"] = math.hypot(*(f[1]+r[1]))
    for reason, fail in (("peak", base["score"] < .20), ("gap", base["gap"] < .04),
                         ("closure", base["closure"] > .60)):
        if fail:
            return dict(base, reason=reason)
    return dict(base, repeat=1, reason="R")


def motion(first, second):
    return estimate(patches(first), patches(second))


def diff(base, trial, delta):
    if base["dx"] is None or trial["dx"] is None:
        return None
    return math.hypot(trial["dx"]-base["dx"]-delta[0], trial["dy"]-base["dy"]-delta[1])


def probe(a, b):
    """干预只移第二灯。R 对应原始图，passed 即四次均通过的 X。"""
    need(a.shape == b.shape == (64, 64) and a.dtype == b.dtype == np.float64, "block")
    strength = min(texture(a), texture(b))
    ref = patches(a)
    out = dict(level=classify(strength), signal=strength, **estimate(ref, patches(b)))
    ok = bool(out["repeat"])
    for name, delta in TRIALS.items():
        t = estimate(ref, patches(inject(b, delta)))
        error = diff(out, t, delta)
        out["r_"+name] = t["repeat"]
        out["e_"+name] = error
        ok = ok and t["repeat"] and error <= .2
    out["passed"] = int(ok)
    return out


def spectrum(a):
    a = np.arcsinh(a/64.)
    c = np.s_[8:56, 8:56]
    mag = np.hypot(a[8:56, 9:57]-a[8:56, 7:55], a[9:57, 8:56]-a[7:55, 8:56])
    pair = np.stack((mag, a[c]))
    pair = W*(pair - (W*pair).sum((1, 2), keepdims=True)/W.sum())
    f = np.fft.fft2(pair)[:, BAND]
    amp = np.sqrt(np.sum(abs(f)**2, axis=1, keepdims=True))
    return np.divide(f, amp, out=np.zeros_like(f), where=amp > 1.e-10)


def cross(a, b):
    return spectrum(a).conj()*spectrum(b)


def evaluate(product, d):
    """返回每块每特征的（零移、相对零移增量、相对反号增量）。"""
    phase = np.exp(1j*(FREQ @ d))
    base = product.real.sum(axis=-1)
    change = np.einsum("...f,f->...", product, phase-1.).real
    vs_negative = -2*np.einsum("...f,f->...", product.imag, phase.imag)
    return np.stack((base, change, vs_negative), axis=-1)


def masks(rows, group):
    return np.array([bool(r["passed" if group == "X" else "repeat"]) for r in rows])


def model(rows, group, use, minimum):
    chosen = [r for b, r in zip(use & masks(rows, group), rows, strict=True) if b]
    if len(chosen) < minimum:
        return len(chosen), None
    return len(chosen), np.median([[r["dx"], r["dy"]] for r in chosen], axis=0)


def folds(rows):
    return np.array([(r["i"]+r["j"])%2 for r in rows])


def align(rows, other, product, group):
    """两个留色折及留另一眼，不按目标块是否容易对齐作删选。"""
    parity = folds(rows)
    result, notes = {}, []
    for tag in ("cross", "other", "train"):
        values = np.full((len(rows), 2, 3), np.nan)
        for fold in ((0, 1) if tag != "other" else (2,)):
            if tag == "other":
                apply = np.ones(len(rows), dtype=bool)
                n, d = model(other, group, np.ones(len(other), dtype=bool), 12)
            else:
                use = parity == fold
                n, d = model(rows, group, use, 6)
                apply = use if tag == "train" else ~use
            if d is not None:
                values[apply] = evaluate(product[apply], d)
            notes.append(dict(group=group, mode=tag, fit_fold=fold, train_n=n,
                              dx=None if d is None else d[0], dy=None if d is None else d[1],
                              targets=int(apply.sum())))
        result[tag] = values
    return result, notes
