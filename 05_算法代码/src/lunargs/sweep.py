"""Local orthographic multiview plane sweep (image-only classical baseline)."""
import numpy as np
from scipy.ndimage import uniform_filter1d, spline_filter1d, map_coordinates


def planes(params):
    step, extent = params["increment_m"], params["max_abs_m"]
    m = round(extent / step)
    if m <= 0 or not np.isclose(m*step, extent):
        raise ValueError("need a symmetric grid with an exact central plane")
    return np.arange(-m, m+1, dtype=float)*step


def box(values, window):
    return uniform_filter1d(uniform_filter1d(values,window,axis=-1),window,axis=-2)


def profile(images, angles, gsd, levels, window=5):
    """Window variance after projecting each physical height into every view.

    Cubic interpolation along samples only. Values outside the true sensor
    support invalidate any affected comparison window for that height.
    """
    data = np.asarray(images, float)
    v, h, w = data.shape
    if len(angles) != v or v < 2 or len(set(angles)) < 2 or gsd <= 0:
        raise ValueError("need known distinct angles and positive pixel pitch")
    if window < 1 or not window % 2 or window > min(h,w) or not np.isfinite(data).all():
        raise ValueError("expected finite valid crops and an odd window")
    y = np.arange(h)[:,None]
    cx = (w-1)/2
    a1 = np.zeros((len(levels),h,w))
    a2 = np.zeros_like(a1)
    good = np.ones((len(levels),1,w),bool)
    for image, a in zip(data, np.deg2rad(angles)):
        u = (np.arange(w)-cx)*np.cos(a) - levels[:,None]*np.sin(a)/gsd + cx
        good &= ((u>=0) & (u<=w-1))[:,None,:]
        # 1D cubic B-splines evaluated at the same x for every row.
        coeff = spline_filter1d(image, order=3, axis=1,mode="mirror")
        ix = np.floor(u).astype(np.int64)
        f = u-ix
        vals = np.zeros_like(a1)
        for shift,weight in [(-1,(1-f)**3),(0,4-6*f**2+3*f**3),
                              (1,1+3*f+3*f**2-3*f**3),(2,f**3)]:
            col = (ix+shift) % (2*w-2)
            col = np.minimum(col, 2*w-2-col)
            vals += coeff[y,col[:,None,:]] * (weight[:,None,:]/6)
        a1 += vals
        a2 += vals**2
    residual = np.maximum(0.,a2/v-(a1/v)**2)
    cost = box(residual, window)
    support = uniform_filter1d(good.astype(float),window,axis=-1)>1-1.e-10
    return np.where(support, cost, np.inf)


def estimate(images, angles, gsd, params):
    levels = planes(params)
    cost = profile(images, angles, gsd, levels, params["window"])
    ids = cost.argmin(axis=0)
    z = levels[ids]
    # Equal-cost ties cannot identify a unique height.
    two = np.partition(cost,1,axis=0)[:2]
    valid = np.isfinite(two[0]) & (two[1] > two[0]+1.e-15)
    return np.where(valid,z,np.nan)
