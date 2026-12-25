"""PT02 窗口、边界、退化族与固定密度的人工反例。"""
import math
from smooth import STEP, expectation, kernel

K = .6
RATIO = 4.


def simpson(n):
    for i in range(n+1):
        yield i/n, (1 if i == 0 or i == n else 4 if i % 2 else 2)


def window(sigma, n):
    # 剪切的 w 空间到地面有单位雅可比。两个球分别在自己的坐标里求积。
    angle = [(math.cos(math.tau*i/64), math.sin(math.tau*i/64)) for i in range(64)]
    source, pulled = [], []
    for a, coef in simpson(n):
        r = 2*a
        for co, si in angle:
            x, y = r*co, r*si
            shift = .5*K*sigma*y*y
            source.append((coef*r*math.exp(-((x-shift)**2+y*y)/2), sigma*x, 0.))
            pulled.append((coef*r*math.exp(-r*r/2), sigma*(x+shift), 0.))
    return (expectation(source)[0]/sigma**2, expectation(pulled)[0]/sigma**2)


def half(n):
    # 仿射半地面，z 为 x1/sigma，score 乘 sigma。
    pair = [(c*math.exp(-.5*(12*z)**2), 12*z, 12*z) for z, c in simpson(n)]
    avg, var = expectation(pair)
    return avg, var-1


def degenerate(sigma, n):
    # 奇次幂均值为 0，偶函数在正半轴求积即可。score 由有理残差的平移导数给出。
    num, den, derivative = [], [], []
    for a, coef in simpson(n):
        z = 36*a
        e = sigma*sigma
        f = z*(e+z*z)/(e+3*z*z)
        df = (e*e+3*z**4)/(e+3*z*z)**2
        wt = coef*math.exp(-.5*f*f)
        den.append(wt)
        num.append(z*z*wt)
        derivative.append(z**3*wt*f*df)
    mass = math.fsum(den)
    return math.fsum(num)/mass-1, math.fsum(derivative)/mass-3


def moment(n, phase=0.):
    z = [RATIO*(j-phase) for j in range(-32, 33)]
    weights = [math.exp(-.5*v*v) for v in z]
    return math.fsum(v**n*w for v, w in zip(z, weights))/math.fsum(weights)


def grid(sigma, phase, n):
    # 局部片的固定物理边界 |x-t0|<0.8。微分时 t0 和网格都不动。
    base, bend, shear, moved, sq = [], [], [], [], []
    for i in range(-n, n+1):
        x = RATIO*sigma*(i-phase)
        for j in range(-n, n+1):
            y = RATIO*sigma*j
            w, s = kernel(x-STEP*1j, y, sigma)
            if abs(x) < .8:
                base.append((w, x, s))
                sq.append((w, x*x, s))
                u = x-1j*STEP
                h = K/(1+K*u)
                v = (u+K*u*u/2)/(1+K*u)
                corrected = v+.5*h*v*v/(1+h*h*(v*v+y*y))
                b, db = kernel(corrected, y, sigma)
                bend.append((b, x, db))
            r = x-.5*K*y*y
            shear.append((kernel(r, y, sigma)[0], x, 0.))
            moved.append((kernel(r+.5*K*sigma*sigma, y, sigma)[0], x, 0.))
    mu, jac = expectation(base)
    b, db = expectation(bend)
    return dict(affine_value=mu/sigma, affine_variation=jac-1,
                affine_square=expectation(sq)[0]/sigma**2-1,
                shear_raw=(expectation(shear)[0]-mu)/sigma**2,
                shear_A=(expectation(moved)[0]-mu)/sigma**2,
                quadratic_B_value=(b-mu)/sigma**3, quadratic_B_variation=(db-jac)/sigma**2)


def analytic():
    a = 2.
    m2 = 1-a/math.expm1(a)
    m4 = 1-(a+a*a/2)/math.expm1(a)
    m = moment(2)
    return {"half_value": math.sqrt(2/math.pi), "half_variation": -2/math.pi,
            "ground_cut": K*m4/2, "residual_cut": K*m2/2,
            "degenerate_value": 8., "degenerate_variation": 24.,
            "affine_variation": m-1, "affine_square": m-1,
            "affine_quarter": moment(1, .25), "shear_raw": K*m*m/2, "shear_A": K*(m*m-m)/2,
            "quadratic_B_variation": K*K*(moment(6)-(m+4)*moment(4))/2,
            "quadratic_B_quarter": K*K*(moment(5, .25)-moment(1, .25)*moment(4, .25))/2}


def tests(level, fine):
    sigma = 1/level
    k = 2 if fine else 1
    out = {}
    out["ground_cut"], out["residual_cut"] = window(sigma, 128*k)
    out["half_value"], out["half_variation"] = half(2048*k)
    out["degenerate_value"], out["degenerate_variation"] = degenerate(sigma, 32768*k)
    grid0 = grid(sigma, 0., 8*k)
    for name in ("affine_variation", "affine_square", "shear_raw", "shear_A", "quadratic_B_variation"):
        out[name] = grid0[name]
    # 固定物理交点 t=1，h=1/(N+1/4)，局部坐标 x 为距该点的有符号距离。
    off = 1/(RATIO*(level//4+.25))
    gridq = grid(off, .25, 8*k)
    out["affine_quarter"] = gridq["affine_value"]
    out["quadratic_B_quarter"] = gridq["quadratic_B_value"]
    return out


def limits():
    refs = analytic()
    for level in (16, 32, 64, 128):
        lo, hi = tests(level, False), tests(level, True)
        for name, expected in refs.items():
            sigma = 1/(level+1) if name.endswith("_quarter") else 1/level
            yield dict(case=name, sigma=sigma, scaled=hi[name], prediction=expected,
                       gap=hi[name]-expected, refinement_gap=abs(hi[name]-lo[name]))

    # 额外检查同格 B 的慢收敛相位；保留上面的全部数据。
    for level in (256, 512, 1024, 2048, 4096):
        for phase, key, item in ((0., "quadratic_B_variation", "quadratic_B_variation"),
                                  (.25, "quadratic_B_quarter", "quadratic_B_value")):
            sigma = 1/(level+4*phase)
            a, b = (grid(sigma, phase, n)[item] for n in (8, 16))
            yield dict(case=key, sigma=sigma, scaled=b, prediction=refs[key],
                       gap=b-refs[key], refinement_gap=abs(a-b))
