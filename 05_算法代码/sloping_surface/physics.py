"""Shared aperture and independent ray/plane intersections, including a Decimal check."""
from decimal import Decimal as D, localcontext

import numpy as np

from grid import F, H, U, V, R, K, Z0, G, QS, rays


def hit(u, v, k=K):
    den = F*U-V*u
    factor = den+k*v
    y = (H-Z0)*v/factor
    yp = -v*y/factor
    z = Z0+k*y
    x = (u*R*H-(U*u+V*F)*z)/den
    xp = -(U*u+V*F)*(y+k*yp)/den
    return x, y, xp, yp


def decimal_trace(q):
    # Unproject camera direction by R^T, then solve t from the plane equation.
    with localcontext() as ctx:
        ctx.prec = 52
        h, f, s, z0 = D(30), D("46.875"), D(".75"), D(".185")
        r = (1+s*s).sqrt()
        a = [(D(2*i+1)-q)/(2*q) for i in range(q)]
        step = D(2)**-22

        def average(k):
            total = D(0)
            for u in a:
                for v in a:
                    dz = (s*u/f-1)/r
                    dy = v/f
                    t = (z0-h)/(dz-k*dy)
                    total += dy*t
            return total/(q*q)
        k = D(".37")
        return float((average(k+step)-average(k-step))/(2*step))


def box(n):
    x, w = np.polynomial.legendre.leggauss(n)
    _, _, _, yp = hit(x[None, :]/2., x[:, None]/2.)
    return float(np.sum(yp*w[None, :]*w[:, None])*.25)


def physical():
    ref, check = box(64), box(32)
    ans = []
    for q in QS:
        u, v = rays(q)
        x, y, _, yp = hit(u, v)
        z = Z0+K*y
        d = H*R+V*x-U*z
        err = max(np.max(abs(F*(U*x+V*z)/d-u)), np.max(abs(F*y/d-v)))
        fd = decimal_trace(q)
        slit = hit(u, 0.*v)[-1]
        ypm = yp.mean()
        if (abs(check-ref) > 1.e-12 or abs(fd-ypm) > 1.e-12 or err > 1.e-12
                or not np.all(slit == 0) or not np.all(yp < 0.)):
            raise ValueError("Invalid independent physical reference")
        ans.append(dict(q=q, Dp=ypm, Dinf=ref, quadrature_gap=check-ref,
                        ray_error=err, decimal_fd=fd, slit=slit.mean(), color=G*ypm,
                        reverse=-G*ypm, constant=0., max_y=abs(y).max()))
    return ans
