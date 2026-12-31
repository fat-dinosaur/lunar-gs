"""独立第三读出。按三维主轴直接算屏幕行向量，以二维伴随矩阵求 q。
不构造打包键，不使用项目投影、事件或合成函数。只输出给定整场的物理图和必要统计。
"""
import numpy as np


def projected(k, field, eye):
    xyz = field["xyz"].astype(float)
    xyz[:, 0] -= eye*k.base
    z = xyz[:, 2]
    f = np.array([k.fx, k.fy])
    xy = xyz[:, :2]/z[:, None]
    mean = xy*f+[k.cx, k.cy]
    # Rodrigues 形式，K 为四元数虚部的叉乘算子，直接除以模长平方。
    w, x, y, h = field["quat"].astype(float).T
    a = np.zeros_like(w)
    K = np.stack([a, -h, y, h, a, -x, -y, x, a], 1).reshape(-1, 3, 3)
    R = np.eye(3)+2*(w[:, None, None]*K+K@K)/(w*w+x*x+y*y+h*h)[:, None, None]
    axes = R*field["scale"][:, None, :]
    rows = (axes[:, :2]-xy[:, :, None]*axes[:, 2:])*f[None, :, None]/z[:, None, None]
    xx, yy = (.30+(rows**2).sum(2)).T
    cross = (rows[:, 0]*rows[:, 1]).sum(1)
    det = xx*yy-cross**2
    if not (det > 0).all():
        raise ValueError("singular screen")
    return mean, xx, yy, cross, det


def ray(k, state, eye, u, v):
    uv, xx, yy, xy, det = projected(k, state, eye)
    x, y = (np.array([u, v])-uv).T
    q = (yy*x*x+xx*y*y-2*xy*x*y)/det
    ids, z = state["id"], state["xyz"][:, 2]
    t, color = 1., 0.
    chain = []
    for i in sorted(np.flatnonzero(q <= 16), key=lambda j: (z[j], ids[j])):
        a = float(state["alpha"][i])*np.exp(-q[i]/2)
        g = float(state["gray"][i])
        chain.append(dict(id=int(ids[i]), index=int(i), z=float(z[i]), q=float(q[i]),
                          opacity=float(a), gray=g, prefix=float(t), contribution=float(t*a*g)))
        color += t*a*g
        t *= 1-a
    tail = 0.
    for rec in reversed(chain):
        rec["behind"] = tail
        tail += rec["opacity"]*(rec["gray"]-tail)
    return chain, float(color)


def full(k, state, n):
    """从远至近合成。没有借用旧图；每个角色重新投影全部旧核。"""
    size = (2, k.height, k.width)
    value = np.zeros(size)
    counts = np.zeros(size, np.int32)
    extra = np.zeros(size, np.int16)
    z = state["xyz"][:, 2]
    order = sorted(range(len(z)), key=lambda j: (z[j], state["id"][j]), reverse=True)
    near = np.full(2, np.inf)
    for eye in range(2):
        uv, xx, yy, cross, det = projected(k, state, eye)
        half = np.sqrt(np.column_stack((xx, yy)))*4
        # 比必要的矩形各多查一个整数带，不靠取整等号决定支持。
        lo = np.maximum(np.floor(uv-half).astype(np.int64)-1, 0)
        hi = np.minimum(np.ceil(uv+half).astype(np.int64)+2, [k.width, k.height])
        for j in order:
            x0, y0 = lo[j]
            x1, y1 = hi[j]
            if x0 >= x1 or y0 >= y1:
                continue
            x = np.arange(x0, x1)-uv[j, 0]
            y = (np.arange(y0, y1)-uv[j, 1])[:, None]
            q = (yy[j]*x*x+xx[j]*y*y-2*cross[j]*x*y)/det[j]
            hit = q <= 16.
            sl = np.s_[eye, y0:y1, x0:x1]
            counts[sl] += hit
            if j >= n:
                near[eye] = min(near[eye], float(np.abs(q-16.).min()))
                extra[sl] += hit
            a = np.where(hit, float(state["alpha"][j])*np.exp(-q/2), 0.)
            value[sl] = value[sl]*(1-a)+a*float(state["gray"][j])
    return value, extra, dict(max_layers=int(counts.max()),
                              old_counts=(counts-extra).sum((1, 2)).tolist(),
                              new_counts=extra.sum((1, 2)).tolist(),
                              min_new_q_gap=near.tolist() if len(z) > n else None)
