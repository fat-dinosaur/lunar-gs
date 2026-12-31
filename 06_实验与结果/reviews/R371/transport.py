"""R371，按登记方程独立复算首轮一维离散算例。无照片输入。"""

from math import ceil, log

import numpy as np


def profile(left, sampled, weights, guard=True):
    """给定权，先二次拟合仿射外观，再返回平滑绝对损失。"""
    w = weights / (weights.sum() + (1e-12 if guard else 0))
    x, y = left - w @ left, sampled - w @ sampled
    a = np.clip((weights*x) @ y / ((weights*x) @ x + (1e-8 if guard else 0)), 0.5, 2)
    b = w @ sampled - a * (w @ left)
    r = a * left + b - sampled
    cost = np.hypot(r, 0.01)
    return (a, b), r, cost, w @ cost


def blurred(data, width):
    if not width:
        return data.copy()
    radius = ceil(3*width)
    offset = np.arange(-radius, radius+1)
    kernel = np.exp(-0.5*(offset/width)**2)
    return np.convolve(np.pad(data, radius, mode="edge"), kernel/kernel.sum(), "valid")


def transmission(x, shift):
    means = np.arange(49, 80, 3) - shift
    points = np.exp(-((x[:, None]-means)**2) / 8.0)
    return np.exp(log(1-0.95) * points.sum(axis=1))


def fit(left, right, u, start, count, limit, foreground=None, mask=False, shape=False):
    """重现原式的阻尼步，包括滞后一拍的未投影梯度平方诊断。"""
    d, g, width = start
    x = np.arange(len(left), dtype=float)
    t = x-u
    envelope = np.column_stack((np.ones_like(t), t))
    for _ in range(count):
        z = x - (d+g*t)
        i = np.floor(z).astype(int)
        valid = (i >= 0) & (i < len(right)-1)
        low = np.clip(i, 0, len(right)-2)
        ix = right[low+1]-right[low]
        y = right[low] + (z-i)*ix
        mass = np.exp(-0.5*(t/width)**2) * valid
        if foreground is not None and foreground > d+0.5:
            mass *= transmission(x, 0)
            if mask:
                mass *= transmission(z, foreground)
        norm = mass / (mass.sum()+1e-12)
        _, err, cost, avg = profile(left, y, mass)
        jac = envelope * ix[:, None]
        jt = jac.T * (mass/cost)
        move = np.linalg.solve(jt @ jac + np.diag([0.001, 0.1]), -(jt @ err))
        d += np.clip(move[0], -limit, limit)
        g = np.clip(g+np.clip(move[1], -0.1, 0.1), -0.65, 0.65)
        if shape:
            grad = -0.5 * ((norm*(cost-avg)) @ (t*t))
            width = np.clip(width**-2 - 0.15*grad, 1/64, 1/2.25)**-0.5
    return np.array([d, g, width]), norm @ (ix*ix)


def edge():
    def rear(x):
        return 0.45 + 0.16*np.sin(0.55*x) + 0.12*np.cos(0.93*x+0.4)

    def front(x):
        return 0.55 + 0.18*np.cos(0.71*x-0.8) + 0.1*np.sin(1.23*x)

    x = np.arange(96.0)
    left = np.where(x < 48, rear(x), front(x))
    right = 0.07 + 0.88*np.where(x < 34, rear(x+6), front(x+14))
    rows = {}
    for assumed in (13, 14, 15):
        for mask in (False, True):
            for adapt in (False, True):
                state, _ = fit(left, right, 41, (7.5, 0, 5), 25, 1, assumed, mask, adapt)
                rows[assumed, mask, adapt] = state
    return rows


def wave(amplitude, levels):
    def texture(x):
        return (0.45 + 0.18*np.sin(np.pi*x/4)
                + amplitude*np.exp(-0.5*((x-64)/12)**2))

    x = np.arange(128.0)
    state = [20, 0, 16]
    diagnostics = []
    for width in levels:
        state, flag = fit(blurred(texture(x), width), blurred(0.9*texture(x+12)+0.05, width),
                          64, state, 15, max(1.5, width))
        diagnostics.append(flag)
    return state[0], diagnostics[0]


def results():
    rows = edge()
    u, v = rows[14, False, False], rows[14, True, True]
    single, _ = wave(0.2, [0])
    multi, high = wave(0.2, [6, 3, 1, 0])
    pure, low = wave(0.0, [6, 3, 1, 0])
    return rows, np.array([*u[:2], *v, single, multi, high, pure, low])


if __name__ == "__main__":
    rows, report = results()
    for name, state in rows.items():
        print(name, *np.round(state, 8))
    print("report", *(float(x) for x in report))
