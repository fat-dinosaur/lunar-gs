"""R358 单灯校正双目，CPU。像素中心从零起，d = uL - uR，单位 px。

输入照片为同形 H×W、开方归一灰度 [0,1]，掩膜为相机有效性。
本模块不打开文件、不设线程、不使用评估域。实拍读入和存证见 R358。
"""
from dataclasses import dataclass
import warnings

import cv2
import numpy as np


@dataclass(frozen=True)
class Problem:
    left: np.ndarray
    right: np.ndarray
    valid_left: np.ndarray
    valid_right: np.ndarray
    candidates: np.ndarray  # 原双目、三个绝对峰、可选场原解
    usable: np.ndarray      # 与臂无关的采样许可
    backup: np.ndarray      # 原双目缺失时的固定后备


@dataclass(frozen=True)
class Match:
    disparity: np.ndarray
    winner: np.ndarray       # 接受的槽，-1 表示使用 backup
    zeroed: np.ndarray       # 无效或越限的输入斜率
    reason: np.ndarray
    counts: dict


REASONS = ('accepted', 'no_window', 'anchor_window', 'anchor_flat',
           'no_contrast', 'no_peak', 'no_gain')
_R = 3
_WIN = 2*_R+1
_VAR = 1.e-8
_OFF = np.arange(-_R, _R+1)
_Y, _X = np.meshgrid(_OFF, _OFF, indexing='ij')
_I, _J = _X.reshape(1,-1), _Y.reshape(1,-1)


def _array(x, shape, *, mask=False):
    v = np.asarray(x)
    if v.shape != shape or (v.dtype != bool if mask else v.dtype.kind not in 'uif'):
        raise ValueError('数组尺寸或类型不符')
    return np.array(v, dtype=bool if mask else np.float64, copy=True, order='C')


def _erode(mask, columns):
    return cv2.erode(mask.astype(np.uint8), np.ones((_WIN,columns), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def _box(x):
    return cv2.boxFilter(x, cv2.CV_64F, (_WIN,_WIN), borderType=cv2.BORDER_CONSTANT)


def _stereo(a, b, l, r):
    """裁片独立 SGBM，保留与 E073 一致的代价参数。"""
    if a.shape[1] <= 373:
        raise ValueError('裁片过窄，须显式传入同址原双目解')
    engine = cv2.StereoSGBM_create(minDisparity=64, numDisparities=304, blockSize=5,
        P1=200, P2=800, preFilterCap=31, disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM)
    a8,b8 = [np.rint(255*x.astype('f4')).astype('u1') for x in (a,b)]
    d = engine.compute(a8,b8).astype(float)/16
    w = a.shape[1]
    xr = np.floor(np.arange(w)-d+.5).astype(int)
    keep = l & (d >= 64) & (d < 368) & (xr >= 0) & (xr < w)
    keep &= np.take_along_axis(r, xr.clip(0,w-1), axis=1)
    return np.where(keep,d,np.nan)


def _absolute(a, b, l, r):
    """按 32 行分块遍历 304 个绝对标签，局部峰平手取小视差。"""
    h,w = a.shape
    out = np.full((h,w,3), np.nan)
    ma,mb = _box(a),_box(b)
    va,vb = _box(a*a)-ma**2, _box(b*b)-mb**2
    ll,rr = _erode(l,7) & (va > _VAR), _erode(r,7) & (vb > _VAR)
    sa,sb = np.sqrt(np.maximum(va,_VAR)), np.sqrt(np.maximum(vb,_VAR))
    for y in range(0,h,32):
        stop = min(h,y+32)
        rows = slice(y,stop)
        extra = slice(max(0,y-_R),min(h,stop+_R))
        inner = slice(y-extra.start,stop-extra.start)
        score = np.full((304,stop-y,w), -np.inf, dtype=np.float32)
        for d in range(64,min(368,w-2*_R)):
            x, u = slice(d,None), slice(None,w-d)
            ab = _box(a[extra,x]*b[extra,u])[inner]
            corr = (ab-ma[rows,x]*mb[rows,u])/(sa[rows,x]*sb[rows,u])
            score[d-64,:,x] = np.where(ll[rows,x] & rr[rows,u] & (corr > 0),
                                       np.minimum(corr,1.), -np.inf)
        peak = np.isfinite(score)
        peak[1:] &= score[1:] > score[:-1]
        peak[:-1] &= score[:-1] >= score[1:]
        score[~peak] = -np.inf
        # 最后一维连续存储，max 的平手按最小标签解决。
        costs = np.ascontiguousarray(score.reshape(304,-1).T)
        del score, peak
        idx = np.arange(len(costs))
        for k in range(3):
            p = costs.argmax(axis=1)
            out[rows,:,k] = np.where(np.isfinite(costs[idx,p]), p+64, np.nan).reshape(stop-y,w)
            for offset in range(-2,3):
                costs[idx,(p+offset).clip(0,303)] = -np.inf
        del costs
    return out


def _support(d, l, r):
    """共同包络。最远横偏移为 3 + 3×.75 + 1，包含线性插值两端。"""
    w = l.shape[1]
    c = np.arange(w)-d
    valid = np.isfinite(c) & (c >= 6.25) & (c <= w-1-6.25)
    x = np.where(valid,c,0.)
    lo = np.maximum(0,np.floor(x-6.25).astype(int))
    hi = np.minimum(w,np.ceil(x+6.25).astype(int)+1)
    missing = np.pad((~_erode(r,1)).cumsum(1), ((0,0),(1,0)))
    return valid & _erode(l,7) & (np.take_along_axis(missing,hi,1) ==
                                  np.take_along_axis(missing,lo,1))


def photo_candidates(left, right, valid_left=None, valid_right=None, *, original=None):
    """照片分支。可传既有原双目视差，空值为 NaN，不得传场或参考。"""
    shape = np.shape(left)
    if len(shape) != 2 or min(shape) < 7:
        raise ValueError('双目图像尺寸过小')
    a,b = (_array(v,shape) for v in (left,right))
    l,r = (np.ones(shape,bool) if m is None else _array(m,shape,mask=True)
           for m in (valid_left,valid_right))
    for img,mask in ((a,l),(b,r)):
        img[~mask] = 0.
        if not np.all(np.isfinite(img) & (img >= 0) & (img <= 1)):
            raise ValueError('有效开方灰度须在 [0,1]')
    d0 = _stereo(a,b,l,r) if original is None else _array(original,shape)
    if np.any(~np.isnan(d0) & (~np.isfinite(d0) | (d0 <= 0) | ~l)):
        raise ValueError('原视差须为有效左图上的正有限数或 NaN')
    peaks = _absolute(a,b,l,r)
    bank = np.concatenate([d0[...,None],peaks],axis=2)
    usable = np.stack([_support(slot,l,r) for slot in bank.transpose(2,0,1)],axis=2)
    backup = np.where(np.isfinite(d0), d0, peaks[...,0])
    return Problem(a,b,l,r,bank,usable,backup)


def field_disparity(z, fb, alpha=None):
    """左眼合成轴深（米）到像素视差，fb 单位 px·m。"""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or not np.isfinite(fb) or fb <= 0:
        raise ValueError('轴深或焦距基线积无效')
    ok = np.isfinite(z) & (z > 0)
    if alpha is not None:
        a = _array(alpha,z.shape)
        ok &= (a > 0) & (a <= 1)
    d = np.full_like(z,np.nan)
    with np.errstate(over='ignore'):
        np.divide(fb,z,out=d,where=ok)
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def with_field(photo, field):
    """只追加场原候选。绝不改变照片槽、绝对峰或原双目解。"""
    h,w = photo.left.shape
    if photo.candidates.shape[-1] != 4:
        raise ValueError('只能给纯照片库追加一次场')
    d = _array(field,(h,w))
    if np.any(~np.isnan(d) & (~np.isfinite(d) | (d <= 0))):
        raise ValueError('无效场视差必须用 NaN')
    l,r = photo.valid_left,photo.valid_right
    bank = np.dstack((photo.candidates,d))
    usable = np.dstack((photo.usable,_support(d,l,r)))
    c = np.arange(w)-d
    valid = np.isfinite(c) & (c >= 0) & (c <= w-1) & l
    x = np.where(valid,c,0.)
    for idx in (np.floor(x),np.ceil(x)):
        valid &= np.take_along_axis(r,idx.astype(int),axis=1)
    backup = np.where(~np.isfinite(photo.backup) & valid,d,photo.backup)
    return Problem(photo.left,photo.right,l,r,bank,usable,backup)


def _direction(d):
    h,w = d.shape
    z = np.pad(d,6,constant_values=np.nan)
    def shift(i,j):
        return z[6+j:6+j+h,6+i:6+i+w]
    samples = []
    for r in (2,4,6):
        for j in (-2,0,2):
            a,b = shift(-r,j),shift(r,j)
            samples.append(np.where(np.abs(.5*(a+b)-d) <= 1., (b-a)/(2*r), np.nan))
    samples = np.stack(samples, axis=2)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        m = np.nanmedian(samples,axis=2)
        mad = np.nanmedian(np.abs(samples-m[...,None]),axis=2)
    return np.where((np.isfinite(samples).sum(2) >= 5) & (mad <= .08), m, np.nan)


def robust_slopes(disparity):
    """九条跨距与平行截线，返回 H×W×2 的 (∂d/∂u, ∂d/∂v)。"""
    d = np.asarray(disparity,dtype=float)
    if d.ndim != 2:
        raise ValueError('需要二维视差')
    d = np.where(np.isfinite(d) & (d > 0),d,np.nan)
    s = np.stack([_direction(d),_direction(d.T).T],axis=2)
    s[~(np.abs(s).sum(2) <= .75)] = np.nan
    return s


def _patches(p, y, x, center, slopes):
    """同一套试探，坏窗只标记，不临时删样本。"""
    yy = y[:,None]+_J
    l = p.left[yy,x[:,None]+_I]
    l -= l.mean(axis=1,keepdims=True)
    ll = np.sum(l*l,axis=1)
    a,b = slopes.T
    # 先做相对偏移，防止大坐标先加后减丢精度。
    base = ((x-center)[:,None]+(1.-a[:,None])*_I-b[:,None]*_J)
    def sample(delta):
        coord = base-delta
        u = np.floor(coord).astype(np.int32)
        t = coord-u
        right = p.right[yy,u]
        right += t*(p.right[yy,np.minimum(u+1,p.right.shape[1]-1)]-right)
        right -= right.mean(axis=1,keepdims=True)
        rr = (right*right).sum(axis=1)
        corr = (l*right).sum(axis=1)/np.sqrt(np.maximum(ll*rr,1.e-30))
        ok = (ll > 49.e-8) & (rr > 49.e-8)
        return np.where(ok, np.clip(corr,-1.,1.), -2.)
    mid, lo, hi = sample(0.), sample(-1.), sample(1.)
    curvature = 2*mid-lo-hi
    peak = ((mid > 0) & (lo >= -1) & (hi >= -1) & (mid > lo) & (mid > hi)
            & (curvature > 1.e-6))
    dx = np.divide(.5*(hi-lo), curvature, where=peak, out=np.zeros_like(mid))
    dx = dx.clip(-.5,.5)
    refined = sample(dx[:,None])
    take = (refined > mid) & (center+dx > 0)
    return mid, peak, center+np.where(take,dx,0.), np.where(take,refined,mid)


def match(problem, slopes=None, *, details=False, block=4096):
    """返回全图原始左像素视差。details=True 时返回 Match 对象。

    slopes 的单位是 px/px，缺失处两项 NaN。形状不对报错，单侧非有限、
    双侧非有限或绝对值和 >0.75 的位置统一退回正面，并逐类计数。
    """
    if not isinstance(block,int) or block <= 0:
        raise ValueError('分块长度必须为正整数')
    p = problem
    shape = p.left.shape
    s = np.zeros((*shape,2)) if slopes is None else _array(slopes,(*shape,2))
    absent = ~np.isfinite(s).all(axis=2)
    wide = ~absent & ((np.abs(s[...,0]) > .75) | (np.abs(s[...,1]) > .75))
    s[wide | absent] = 0.
    wide |= np.abs(s).sum(axis=2) > .75
    s[wide] = 0.
    zeroed = wide | absent
    raw = p.candidates[...,0]
    has = np.isfinite(raw)
    hold = has & ~p.usable[...,0]
    out = p.backup.copy()
    win = np.full(shape,-1,dtype=np.int8)
    compare = np.full(shape,-np.inf)
    contrasted = np.zeros(shape,bool)
    qualified = np.zeros(shape,bool)
    flat = np.zeros(shape,bool)
    tries = []
    for slot in range(p.candidates.shape[2]):
        ys,xs = np.nonzero(p.usable[...,slot])
        tries.append(int(ys.size))
        for offset in range(0,len(ys),block):
            ids = slice(offset,offset+block)
            ix = ys[ids],xs[ids]
            mid,peak,estimate,score = _patches(p,*ix,p.candidates[...,slot][ix],s[ix])
            if slot == 0:
                flat[ix] = mid < -1
                compare[ix] = mid
            contrasted[ix] |= mid >= -1
            qualified[ix] |= peak
            cost = np.where(has[ix] & (np.abs(estimate-raw[ix]) > 1.), 2/49, 0.)
            adjusted = score-cost
            take = peak & ~hold[ix] & ~flat[ix] & (adjusted > compare[ix]+1.e-9)
            update = ix[0][take],ix[1][take]
            compare[update] = adjusted[take]
            win[update] = slot
            out[update] = estimate[take]
    reason = np.select([win >= 0,hold,flat,~p.usable.any(2),~contrasted,~qualified],
                       [0,2,3,1,4,5],default=6).astype(np.uint8)
    finite = np.isfinite(out)
    if np.any(has & ~finite) or np.any(finite & (out <= 0)):
        raise ArithmeticError('原答丢失或视差非正')
    if not details:
        return out
    counts = dict(total=out.size, raw=int(has.sum()), answered=int(finite.sum()),
                  filled=int((~has & finite).sum()), missing=int((~finite).sum()),
                  lost=int((has & ~finite).sum()), changed=int((has & (out != raw)).sum()),
                  bad_slopes=int(absent.sum()), wide_slopes=int(wide.sum()),
                  zeroed=int(zeroed.sum()), slots=tries, samples=196*sum(tries),
                  winners=[int((win == k).sum()) for k in range(len(tries))],
                  reasons={name:int((reason == k).sum()) for k,name in enumerate(REASONS)})
    return Match(out,win,zeroed,reason,counts)
