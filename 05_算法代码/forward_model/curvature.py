"""Local curvature bias diagnostic stated in FOLLOWUP.md, independent of fits."""
import numpy as np


def probe(degrees, scale):
    # Exact kernel expectation approximated by a tensor-product Gaussian
    # quadrature over independent normal optical and uniform pixel offsets.
    t, wp = np.polynomial.legendre.leggauss(20)
    r, wg = np.polynomial.hermite.hermgauss(64)
    w = np.outer(wp/2, wg/np.sqrt(np.pi))
    offset = scale*(0.5*t[:, None]+0.55*np.sqrt(2)*r[None, :])
    a, k, gsd = 0.72, 2*np.pi/11., 0.5
    theta = np.deg2rad(degrees)
    s = np.sin(theta)
    j0 = np.cos(theta)-0.45*s
    u = -s*a+offset  # keep the detector coordinate fixed when differentiating
    x = offset/j0
    for _ in range(12):
        j = j0+s*a*k*np.sin(k*x)
        x -= (j0*x - s*a*np.cos(k*x)-u)/j
    if np.max(np.abs(j0*x-s*a*np.cos(k*x)-u)) > 1.e-11:
        raise ArithmeticError("inverse warp did not converge")
    j = j0+s*a*k*np.sin(k*x)
    radiance = 0.42+0.10*x
    physical = (w*radiance).sum()
    wrong = (w*radiance/j).sum()/(w/j).sum()
    derivative = (w*0.10*s*np.cos(k*x)/j).sum()
    displacement = -gsd*(wrong-physical)/derivative
    coefficient = gsd*(0.55**2+1/12)*a*k*k/j0**2
    normalized = displacement/scale**2
    return displacement, normalized, coefficient, abs(normalized/coefficient-1)


if __name__ == "__main__":
    for angle in (-16., 16.):
        error = []
        print("degrees, scale, shift_m, shift_over_scale_sq_m, limit_m, relative_error")
        for t in (1., 0.5, 0.25, 0.125):
            values = probe(angle, t)
            error.append(values[-1])
            print(angle, t, *(f"{v:.9f}" for v in values))
        print("passed", bool(error[-1] < 0.01 and error[-1] <= error[-2]/2))
