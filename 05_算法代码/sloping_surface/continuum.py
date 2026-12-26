"""No transmittance, no cutoff, no low pass. Continuous square in object coordinates."""
import numpy as np

from grid import U, V, F, K, H, R, Z0, rays, save, out
from physics import hit


def integrate(q, sigma, n):
    nodes, weights = np.polynomial.legendre.leggauss(n)

    def around(x):
        a, b = max(-10., (-2.-x)/sigma), min(10., (2.-x)/sigma)
        # Quadrature nodes are chosen at the base geometry. The integrand derivative
        # holds each world sample and weight fixed. Constant quadrature factors cancel.
        return .5*sigma*((a+b)+(b-a)*nodes)

    u, v = rays(q)
    x, y, xp, yp = hit(u, v)
    wi = weights[:, None]*weights
    out_m, out_s = [], []
    for j in range(q*q):
        dx, dy = around(x[j])[None, :], around(y[j])[:, None]
        rr = (dx*dx+dy*dy)/sigma**2
        a = (dx*xp[j]+dy*yp[j])/sigma**2
        den = F*U-V*u[j]+K*v[j]
        depth = F*(H-Z0)/den
        ratio = 1.+(V*dx-U*K*dy)/depth
        deriv = -U*(dy+y[j])/depth+ratio*v[j]/den

        def mprime(power, logder):
            weight = wi*np.exp(power)
            mean = (weight*dy).sum()/weight.sum()
            return (weight*(dy-mean)*logder).sum()/weight.sum()

        out_s.append(mprime(-.5*rr, a))
        out_m.append(mprime(-.5*rr*ratio**2, ratio*ratio*a-ratio*deriv*rr))
    return np.mean(out_m), np.mean(out_s), yp.mean()


def main(path):
    rows = []
    theory = 4*U**2/(H-Z0)
    for n in (4, 8, 16, 32, 64):
        sigma = 1.25/n
        coarse = integrate(16, sigma, 64)
        fine = integrate(16, sigma, 96)
        err = max(abs(a-b) for a, b in zip(coarse, fine, strict=True))
        val = (fine[0]-fine[1])/sigma**2
        rows.append(dict(n=n, q=16, sigma=sigma, local=fine[0], surface=fine[1], Dp=fine[2],
                         err=err, coefficient=val, theory=theory, relative=val/theory-1))
    save(path/"continuum.csv", rows)


if __name__ == "__main__":
    main(out())
