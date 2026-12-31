"""R368 独立回读器。以四元数的向量公式恢复旋转，逐瓦片做双眼前缀透射。"""
import numpy as np


def decode(scene):
    q = scene["quat"].astype(float)
    lengths = np.linalg.norm(q, axis=1)
    if np.any(abs(lengths-1) > 2e-6):
        raise ValueError("非单位四元数")
    q /= lengths[:, None]
    v, w = q[:, 1:], q[:, 0]
    cross = np.cross(np.eye(3)[None, :, :], v[:, None, :])
    R = ((2*w*w-1)[:, None, None]*np.eye(3) +
         2*v[:, :, None]*v[:, None, :] + 2*w[:, None, None]*cross)
    if (np.max(abs(np.linalg.det(R)-1)) > 1e-12 or
            np.max(abs(R.transpose(0, 2, 1)@R-np.eye(3))) > 1e-12):
        raise ValueError("旋转不正交或存在反射")
    return (R*scene["scale"].astype(float)[:, None, :]**2) @ R.transpose(0, 2, 1)


def screen(scene, cov, camera, eye, clip):
    fx, fy = camera["fx"], camera["fy"]
    x, y, z = scene["xyz"].astype(float).T
    a, b = (x-eye*camera["base"])/z, y/z
    uv = np.column_stack((fx*a+camera["cx"], fy*b+camera["cy"]))
    if clip:
        tx, ty = .65*camera["width"]/fx, .65*camera["height"]/fy
        a, b = np.clip(a, -tx, tx), np.clip(b, -ty, ty)
    xx, yy, zz = cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2]
    xy, xz, yz = cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2]
    S = np.empty((len(z), 2, 2))
    S[:, 0, 0] = (xx-2*a*xz+a*a*zz)*(fx/z)**2
    S[:, 1, 1] = (yy-2*b*yz+b*b*zz)*(fy/z)**2
    S[:, 0, 1] = S[:, 1, 0] = (xy-a*yz-b*xz+a*b*zz)*fx*fy/(z*z)
    return uv, S


def parameters(scene, cov, camera):
    """独立以 (u,v,d) 块矩求条件斜率和厚度，避免使用构造时保存的目标。"""
    _, L = screen(scene, cov, camera, 0, False)
    _, R = screen(scene, cov, camera, 1, False)
    xyz = scene["xyz"].astype(float)
    z = xyz[:, 2]
    fx, fy = camera["fx"], camera["fy"]
    k = fx*camera["base"]/z**2
    cross = -(cov[:, :2, 2]-xyz[:, :2]/z[:, None]*cov[:, 2, 2, None])
    cross *= (k/z)[:, None]*[fx, fy]
    grad = np.linalg.solve(L, cross[:, :, None])[:, :, 0]
    s2 = cov[:, 2, 2]*k*k - (cross*grad).sum(1)
    a = np.linalg.det(L)/L[:, 1, 1]
    b = np.linalg.det(R)/R[:, 1, 1]
    rho = (1-grad[:, 0])*np.sqrt(a/b)
    return rho, grad, s2, a, b


def raster(scene, cov, camera, eye):
    """中心排序模型的实际 CPU 整图重放，不加载 GPU 或任何参考影像。"""
    h, w = camera["height"], camera["width"]
    uv, S = screen(scene, cov, camera, eye, True)
    S += .30*np.eye(2)
    inv = np.linalg.inv(S)
    mid = S.trace(axis1=1, axis2=2)*.5
    radius = np.ceil(3*np.sqrt(mid+np.sqrt(np.maximum(.1, mid*mid-np.linalg.det(S)))))
    tile = 16
    lo = np.maximum(0, np.floor((uv-radius[:, None])/tile)).astype(int)
    hi = np.maximum(0, np.floor((uv+radius[:, None]+tile-1)/tile)).astype(int)
    z = scene["xyz"][:, 2].astype(float)
    order = np.argsort(z, kind="stable")
    opacity = scene["alpha"].astype(float)
    gray = scene["gray"].astype(float)
    pages = np.zeros((3, h, w), float)
    for y in range(0, h, tile):
        line = order[(lo[order, 1] <= y//tile) & (hi[order, 1] > y//tile) & (z[order] > .2)]
        end_y = min(y+tile, h)
        for x in range(0, w, tile):
            ix = line[(lo[line, 0] <= x//tile) & (hi[line, 0] > x//tile)]
            if not ix.size:
                continue
            end_x = min(x+tile, w)
            Y, X = np.mgrid[y:end_y, x:end_x]
            dx = X.ravel()-uv[ix, 0, None]
            dy = Y.ravel()-uv[ix, 1, None]
            sq = ((dx*inv[ix, 0, 0, None]+2*dy*inv[ix, 0, 1, None])*dx
                  + dy**2*inv[ix, 1, 1, None])
            a = np.minimum(.99, opacity[ix, None]*np.exp(-.5*sq))
            a[a < 1/255] = 0
            t = np.cumprod(1-a, axis=0)
            a[1:] *= t[:-1]
            a[t < 1.e-4] = 0
            mass = a.sum(0)
            depth = np.divide(z[ix] @ a, mass, out=np.zeros_like(mass), where=mass > 1.e-6)
            pages[:, y:end_y, x:end_x] = np.stack((gray[ix] @ a, mass, depth)).reshape(
                3, end_y-y, end_x-x)
    return pages
