"""R003. 独立解析反例与有限幅度检验。无作者模块，无真实影像。"""
import json
from pathlib import Path

import numpy as np
from scipy.special import erf, erfi, ndtr, ndtri

N = np.linalg.norm
HERE = Path(__file__).resolve().parent


def axes(radius=3.0, n=25):
    grid = np.linspace(-radius, radius, n)
    return tuple(a.ravel() for a in np.meshgrid(grid, grid))


def residual(v, *basis):
    b = np.column_stack(basis)
    return v - b @ np.linalg.lstsq(b, v, rcond=1e-12)[0]


def gaussian(x, y, w=4.0):
    f = np.exp(-(x*x + y*y) / (2*w*w))
    return f, -x*f/(w*w), -y*f/(w*w)


def intensity(x, y, depth, t, d, F, f=gaussian, s0=(0., 0.)):
    """牛顿法沿回投方向解 r = a f(x−t r)，再用同貌条件的精确亮度比。"""
    r = np.zeros_like(x)
    for _ in range(8):
        h, hx, hy = f(x-t[0]*r, y-t[1]*r)
        r -= (r-depth*h)/(1+depth*(t[0]*hx+t[1]*hy))
    u, v = x-t[0]*r, y-t[1]*r
    h, hx, hy = f(u, v)
    assert np.max(np.abs(r-depth*h)) < 1e-12
    denom = 1+depth*(s0[0]*hx+s0[1]*hy)
    numer = denom+depth*(d[0]*hx+d[1]*hy)
    rho = F(u, v)*np.sqrt(1+depth**2*(hx*hx+hy*hy))/denom
    assert min(denom.min(), numer.min(), rho.min()) > 0 and rho.max() < 1
    return F(u, v)*numer/denom


def shift():
    # Ω=[−3,3]²，间距 0.25，独立点样本。y 平移限幅示范。
    x, y = axes()
    w, c, a, T, U = 4., .02, .16, .8, .6
    sigma = np.sqrt(.013**2 + 2*.009**2)
    b = np.sqrt(2)*w

    def F(u, v):
        return .45 + c*w*np.sqrt(np.pi/2)*(erfi(u/b) + erf(v/b))

    fx = c*np.exp((x/b)**2)
    fy = c*np.exp(-(y/b)**2)
    f = gaussian(x, y)[0]
    B = (np.ones_like(x), F(x,y), fx, fy, x*fy-y*fx)
    grad = np.column_stack([fx, fy])
    eig = np.linalg.eigvalsh(grad.T @ grad)
    jx, jy = -T*f*fx, -U*f*fy
    px, py = N(residual(jx, *B)), N(residual(jy, *B))
    assert eig[0] > 1e-6 and px < 1e-10 and py > 1e-3
    assert N(jx) > N(jy) > 0 and N(jx+T*fy) < 1e-10

    def image(depth, p=0.):
        return intensity(x, y+p, depth, (T,0), (0,0), F)

    step = 1.e-5
    diff = np.max(np.abs((image(step)-image(-step))/(2*step)-jx))
    assert diff < 1.e-7
    # 在 ±0.08 m 的配准盒内，两种假设的干扰可不同。
    def gap(z):
        return N(image(z, z*T/2)-F(x,y-z*T/2))

    order = np.log2(gap(a)/gap(a/2))
    assert abs(order-2) < .02
    # 仅 y 平移，固定深度。包围所有连续位姿，离散网格只核对余项。
    certificates = []
    for p in [.01, .08]:
        radius = 3+p+a*T
        fx_max = c*np.exp((radius/b)**2)
        hf = fx_max*radius/w**2
        slope = np.exp(-.5)/w
        bound0 = .5*hf*p*p
        bound1 = .5*hf*(p+a*T)**2 + fx_max*a*T*slope*(p+a*T)
        r0 = max(N(F(x,y+q)-F(x,y)-q*fy) for q in np.linspace(-p,p,33))
        r1 = max(N(image(a,q)-F(x,y)-q*fy-a*jx) for q in np.linspace(-p,p,33))
        scale = np.sqrt(len(x))
        assert r0 <= scale*bound0 and r1 <= scale*bound1
        gap_linear = max(a*T-2*p, 0)*N(fy)/sigma
        gap_cert = max(gap_linear-scale*(bound0+bound1)/sigma, 0.)
        certificates.append(dict(max_y_shift_m=p, linear=gap_linear,
                                 residual_allowance=scale*(bound0+bound1)/sigma,
                                 gap=gap_cert, guarantee=ndtr(gap_cert-ndtri(.95))))
    assert certificates[0]['gap'] > 0 and certificates[1]['gap'] == 0
    return dict(eigenvalues=eig.tolist(), raw=[N(jx),N(jy)], projected=[px,py],
                derivative_error=diff, depth_m=a, paired_gap=gap(a),
                halving_order=order, sigma_difference=sigma, bounds=certificates)


def crossed():
    x, y = axes()
    t, k, c = .45, .02, .4
    X, Y = k*x, k*y
    A, B = .25, .50
    ex, ey = np.exp(-X), np.exp(-Y)
    F = c*np.exp(X)
    # 两个中心均在原点的强凹坑形。分别给两个候选取不利形状。
    f1 = 1+A+B-A*ex-(B+A*X)*ey-B*Y
    f2 = 1+A*(1-ex-X)-.5*B*Y*Y
    rot = -Y*F
    j1 = -t*k*F*(f1+(B+A*X)*ey-B)
    j2 = t*k*F*A*(ex-1)
    assert np.min(ex*(B+A*X)-A*ey) > 0
    assert min(f1.min(),f2.min()) > .99 and max(f1.max(),f2.max()) <= 1+1.e-12
    assert N(j1-t*k*(A*c-(1+A)*F-B*rot)) < 1e-10
    assert N(j2-t*k*A*(c-F)) < 1.e-10
    basis = (np.ones_like(F),F,rot)
    exact = [N(residual(j, *basis)) for j in [j1,j2]]
    assert max(exact) < 1e-10 and min(N(j1),N(j2)) > 1e-6
    # 原中心高斯。只投掉平移，严格正下界不可能与纹理无关。
    g, gx, gy = gaussian(x,y)
    near = []
    for eps in [1e-1,1e-2,1e-3,1e-4]:
        level = c*np.exp(eps*g)
        dx, dy = eps*level*gx, eps*level*gy
        J = [-.6*g*dx-.45*level*gy, -.6*g*dy+.45*level*gx]
        free = max(N(residual(j,dx,dy)) for j in J)
        bound = .6*max(N(g*dx),N(g*dy))
        assert 0 < free <= bound
        near.append(dict(eps=eps, min_raw=min(map(N,J)), max_projected=free, upper=bound))

    # 固定 a0 后冻结非高斯形状。只需增益和偏置，两片同时精确同貌。
    a, D, b = .16, .0002, .0004
    v = a*t
    G = (1-D/c)*np.exp(-.8*k*v) - b

    def shape(u, w):
        P, Q = D*np.exp(-k*u)/c, b*np.exp(-k*w)
        height = (np.log1p(-P)-np.log(G+Q))/(k*v)
        return height, P/(v*(1-P)), Q/(v*(G+Q))

    def level(u, w):
        return c*np.exp(k*u)-D

    f, fx, fy = shape(x,y)
    assert .7 < f.min() and f.max() < .9 and abs(G-1)<.004 and D<.003
    I1 = intensity(x,y,a,(t,0),(0,-t),level,shape)
    I2 = intensity(x,y,a,(0,t),(t,0),level,shape)
    L = level(x,y)
    err = [np.max(np.abs(I1-G*(L+D))),np.max(np.abs(I2-L-D))]
    assert max(err) < 1e-10
    # 此 f 不能随复算深度改变。验证在零深度原始切向仍非零。
    j = [-t*(k*(L+D)*f+L*fy), t*L*fx]
    return dict(centered=dict(raw=[N(j1),N(j2)], after=exact),
                translation_limit=near,
                exact_patch=dict(gain=G, offsets=[G*D,D], shape_range=[f.min(),f.max()],
                                 raw_zero_depth=[N(z) for z in j], max_errors=err))


def fixed_gaussian():
    """有限深度且同光。原中心高斯，仅 y 平移就使大角度片与平地完全重合。"""
    x, y = axes()
    a, T, U, p, w, n = .16, .8, .6, .04, 4., 1200
    v = a*T

    def level(u, s):
        z = u.copy()
        for j in range(n):
            z += v*np.exp(-(z*z+(s+j*p)**2)/(2*w*w))
        return .45 + .15*np.tanh((z-5)/4)

    def final_coord(x, y, shift, t):
        q = y+shift
        u = q.copy()
        for _ in range(6):
            f = np.exp(-(x*x+u*u)/(2*w*w))
            u -= (u+a*t*f-q)/(1-a*t*f*u/w**2)
        assert np.max(abs(u+a*t*gaussian(x,u)[0]-q)) < 1e-12
        return u

    pit = intensity(x,y,a,(T,0),(0,0),level)
    flat = level(x,y+p)
    raw = N(pit-level(x,y))
    err = np.max(abs(pit-flat))
    assert err < 1.e-10 and raw > .01
    # 同样的平移范围，反向求取小角度 y 片在单个点上的两组最接近均值。
    u, s = np.array([0.]), np.array([1.])
    ymax = final_coord(u,s,p,U)
    delta = (level(u,ymax)-level(u,s-p))[0]
    assert ymax[0] < 1-p and delta > 1.e-6
    start = y.min()+n*p
    return dict(max_shift_m=p, high_raw_norm=raw, max_aligned_error=err,
                low_margin=delta, low_max_surface_y_m=ymax[0],
                tail_bound_m=v*np.exp(-.5*(start/w)**2)*(1+w*w/(start*p)))


def fixed_direction():
    """同光、同方位，连续非线性映射恰好移动一个纹理周期。"""
    x, y = axes(1.,101)
    a, T, R0 = .16, .8, 4.
    angle = np.arcsin(a*T/(2*R0))

    def coords(u, v):
        R = R0*np.exp(-.5*(v/R0)**2)
        r = np.arcsin(u/R - np.sin(angle))+angle
        rx = 1/(R*np.cos(r-angle))
        ry = rx*u*v/R0**2
        return R, r, rx, ry

    def shape(u,v):
        R, r, rx, ry = coords(u,v)
        f = R/R0 * np.cos(r)
        return f, -R/R0*np.sin(r)*rx, -v/R0**2*f - R/R0*np.sin(r)*ry

    def F(u,v):
        return .4+.08*np.sin(np.pi*coords(u,v)[1]/angle)

    f = shape(x,y)[0]
    _, r, rx, _ = coords(x,y)
    fx = .08*np.pi/angle*np.cos(np.pi*r/angle)*rx
    j = [-t*f*fx for t in [T,T/2]]
    ref = F(x,y)
    diffs = [intensity(x,y,a,(t,0),(0,0),F,shape)-ref for t in [T,T/2]]
    rms = [N(v)/np.sqrt(len(x)) for v in diffs]
    assert np.max(abs(diffs[0])) < 1e-10 and rms[1] > .05
    assert N(j[0]) == 2*N(j[1])
    return dict(angle_parameter=angle, raw_rms=[N(z)/np.sqrt(len(x)) for z in j],
                finite_rms=rms, max_high=abs(diffs[0]).max())


def interaction():
    """交叉项符号、固定坐标二阶项、精确方向性材料混淆。"""
    x, y = axes(12.,25)
    t, beta, a = .8, .5, .16
    d = beta*t
    f, fx, _ = gaussian(x,y)

    def F(u,v):
        return .6*gaussian(u,v)[0]**beta

    base = F(x,y)
    geom = -t*f*beta*base*(-x/16)
    light = d*base*fx
    assert N(geom+light) < 1e-10 and N(geom) > .1

    def error(z):
        return intensity(x,y,z,(t,0),(d,0),F)-base

    coeff = base*f*f*beta*.5*(t*t/16-beta*(t*x/16)**2)
    h = 1.e-3
    err = np.max(np.abs((error(h)+error(-h))/(2*h*h)-coeff))
    assert err < 1e-7
    # 垂直换光时，即使不放开逐像素反照率，一个系数就够。
    pit = intensity(x,y,a,(0,0),(d,0),F)
    flat = base*(1+a*d*fx)
    assert np.max(abs(pit-flat)) < 1e-10
    return dict(raw_geometry=N(geom), raw_light=N(light), joint=N(geom+light),
                quadratic_error=err, finite=N(error(a)),
                halving_order=np.log2(N(error(a))/N(error(a/2))),
                material_error=np.max(abs(flat-pit)))


if __name__ == "__main__":
    data = {fn.__name__:fn() for fn in (shift,crossed,fixed_gaussian,fixed_direction,interaction)}
    result = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    (HERE/"examples.json").write_text(result+"\n", encoding="utf-8", newline="\n")
    print(result)
