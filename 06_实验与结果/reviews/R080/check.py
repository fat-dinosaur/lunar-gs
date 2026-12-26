"""R080 synthetic quadrature checks. No input files or imports from the project."""
from mpmath import mp

mp.dps = 44
pi = mp.pi
sin, cos, tan, log, sqrt = mp.sin, mp.cos, mp.tan, mp.log, mp.sqrt
one = mp.mpf(1)
half = one / 2
nodes, weights = mp.gauss_quadrature(72, "legendre")


def nstr(x, digits=16):
    return mp.nstr(x, digits, min_fixed=-4, max_fixed=4)


def grid(points):
    for l, r in zip(points, points[1:]):
        for z, w in zip(nodes, weights):
            yield (l + r + (r - l) * z) / 2, (r - l) * w / 2


def cuts(first):
    pts = [mp.mpf(0)]
    while 0 < first < pi / 2:
        pts.append(first)
        first *= 8
    return pts + [pi / 2]


def profile(B, t):
    """R080 arcsine reduction. Evaluate K and the regularized objective."""
    r = tan(B / 2)
    c = r * t
    delta = 1 - 1 / c
    if abs(delta) < mp.mpf("1e-40"):
        delta = mp.mpf(0)
    pts = cuts(delta / (3 * c))
    rows = []
    for psi, w in grid(pts):
        x = r * sin(psi)
        u = mp.atan(x)
        S2 = (t * x) ** 2
        D = tan(t * u) ** -2 - 1 / S2
        rows.append((2 * w / pi, S2, D))
    K = 1 + mp.fsum(w * d for w, _, d in rows)

    def derivative(a):
        terms = mp.fsum(w * d * (s / (a*a+s))**2 / (1+a*a*d*s/(a*a+s))
                        for w, s, d in rows)
        return 1 / (1+a) - 1 / sqrt(a*a+c*c) - a * terms

    if delta > 0:
        a0 = delta / K
        a = mp.findroot(derivative, (a0, 2*a0), tol=mp.mpf("1e-38"))
        assert 0 < a < min(1, (c*c-1)/2)
    else:
        a = mp.mpf(0)
    R = mp.fsum(w * mp.log1p(a*a*d*s/(a*a+s)) for w, s, d in rows) / 2
    gain = mp.log1p(a) - mp.asinh(a/c) - R

    def base(psi):
        x = r * sin(psi)
        u = mp.atan(x)
        return log(sin(u)**2 / u * cos(t*u) / sin(psi)) - 9*u*u/8

    N0 = pi / 4 * mp.exp(mp.fsum(2*w/pi * base(psi) for psi, w in grid(pts)))
    return (1-a)/(1+a), N0 * mp.exp(gain), delta, K, a, gain


def direct(B, t, lam):
    """R077 original angular variable. No transformed arcsine or K formulas."""
    q = tan(B/4)**2
    b, h = sin(B/2), cos(B/2)

    def kernel(theta, root):
        y = theta / 2
        omega = 2 * mp.asin(b*sin(y))
        tau = t * omega
        density = (1-q*q) / (1+2*q*cos(theta)+q*q) / pi
        denom = (1-lam)**2 + 4*lam*sin(tau/2)**2
        if root:
            return density * (cos(tau)-lam) / denom
        r = sqrt(1-b*b*sin(y)**2)
        first = b*cos(y) / r
        second = -b*h*h*sin(y) / (2*r**3)
        k = sqrt(-pi * second / (8*first))
        H = mp.exp(-9*omega**2/32) * mp.sinc(omega/2)
        return density * log(H*sin(omega)*sin(tau)*k / sqrt(denom))

    breaks = [0, pi/2, pi]
    if lam != 1:
        breaks = cuts((1-lam) / (t*b)) + [pi]
    value = mp.quad(lambda theta: kernel(theta, False), breaks)
    if lam != 1:
        first_order = mp.quad(lambda theta: kernel(theta, True), breaks)
    else:
        first_order = None
    return sqrt(pi/h) * mp.exp(value), first_order


def measure(B, t, lam):
    """Positive mixture computed from the cut and pole in DUAL.md."""
    b, h = sin(B/2), cos(B/2)
    eta = (1+lam) / (1-lam)
    constant = 1 / (1+eta**2 * tan(t*B/2)**2)
    terms = []
    if lam > 0:
        y = mp.atanh(1/eta) / t
        pole = mp.sinh(y)**2 / (b*b+mp.sinh(y)**2)
        mass = (1-pole) * mp.coth(y) / (eta*t*(1-1/eta**2))
        terms.append((pole, mass))
    # s=cosh^2(y)/(cosh^2(y)-b^2), w=pi/2+i*y on the upper cut.
    # The cutoff y=84 is a numerical choice, not an interval certificate.
    for y, w in grid([0, 1, 3, 7, 15, 35, 84]):
        cy2 = mp.cosh(y)**2
        s = cy2 / (cy2-b*b)
        dlog = 2*b*b*mp.tanh(y)/(cy2-b*b)
        jump = -mp.im(1 / (1+eta**2*tan(t*(pi/2+1j*y))**2))
        assert jump > 0
        terms.append((s, w*dlog*jump/pi))
    errors = []
    for X in (0, 1, 30):
        true_value = 1/(1+eta**2*tan(t*mp.asin(b*sqrt(one*X/(1+X))))**2)
        reconstructed = constant + mp.fsum(w*s/(s+X) for s, w in terms)
        errors.append(abs(true_value-reconstructed))
    V0 = constant + mp.fsum(w*(h*sqrt(s)-1)/(h*sqrt(s)+1) for s, w in terms)
    return max(errors), (V0+lam) / (1-lam*lam)


def main():
    print("R080 synthetic checks / mpmath dps =", mp.dps)
    print("B/pi t lambda N abs_N_error abs_F_error max_cut_error")
    for beta in (half, 3*one/4, 7*one/8):
        B = beta*pi
        for t in (one/4, half):
            lam, N, *_ = profile(B, t)
            direct_N, F = direct(B, t, lam)
            error = abs(N-direct_N)
            assert error < mp.mpf("1e-27")
            if F is not None:
                assert abs(F) < mp.mpf("1e-27")
            worst = 0
            for j in (mp.mpf(0), one/3, 9*one/10, lam):
                if j == 1:
                    continue
                e, z = measure(B, t, j)
                worst = max(worst, e)
                if j == lam:
                    worst = max(worst, abs(z))
            assert worst < mp.mpf("1e-27")
            print(nstr(beta), nstr(t), nstr(lam), nstr(N), nstr(error, 4),
                  "boundary" if F is None else nstr(abs(F), 4), nstr(worst, 4),
                  flush=True)
    print("t c K a log_gain a*K/d 2*K*log_gain/d^2")
    for t in (one/4, half):
        for j in (-64, 0, 64, 256, 1024, 4096):
            c = 1 + one/j if j else one
            B = 2*mp.atan(c/t)
            _, _, d, K, a, gain = profile(B, t)
            ratios = ["-", "-"]
            if j <= 0:
                assert a == gain == 0
            else:
                ratios = [a*K/d, 2*K*gain/d**2]
                assert max(abs(v-1) for v in ratios) < 4*d
                ratios = [nstr(v, 11) for v in ratios]
            print(nstr(t), nstr(c), nstr(K, 11), nstr(a, 11), nstr(gain, 11),
                  *ratios, flush=True)
    print("B/pi T TV_integral_error")
    for beta in (half, 3*one/4, 7*one/8):
        h = cos(pi*beta/2)
        b = sin(pi*beta/2)

        def angular(theta):
            y = theta/2
            return sqrt(pi*h*h*tan(y)/(16*(1-b*b*sin(y)**2)))

        def transformed(v):
            return sqrt(v/((1+v*v)*(1+h*h*v*v)))

        T = 4/pi**2 * mp.quad(angular, [0, pi/2, pi])
        alt = 2*sqrt(pi)*h/pi**2 * mp.quad(transformed, [0, 1, mp.inf])
        assert abs(T-alt) < mp.mpf("1e-22")
        print(nstr(beta), nstr(T), nstr(abs(T-alt), 4))


if __name__ == "__main__":
    main()
