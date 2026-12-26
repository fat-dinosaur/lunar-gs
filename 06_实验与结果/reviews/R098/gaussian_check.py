"""Finite quadrature cross-check only. Independent from the integer certificate."""
from mpmath import mp

mp.dps = 38
pi, sin, cos, tan = mp.pi, mp.sin, mp.cos, mp.tan
one = mp.mpf(1)


def example(beta, t):
    B = beta * pi
    b, h = sin(B/2), cos(B/2)
    sig = tan(B/4)
    r = tan(B/2)

    def E(func):
        return 2/pi * mp.quad(lambda psi: func(mp.atan(r*sin(psi))), [0, pi/2])

    def root(lam):
        return E(lambda u: (cos(2*t*u)-lam)/((1-lam)**2+4*lam*sin(t*u)**2))

    if t*r <= 1:
        lam = one
    else:
        # These seeds apply only to the three interior examples below.
        seed = {(6, 4): '0.87', (7, 2): '0.95', (7, 4): '0.48'}
        z = mp.mpf(seed[(int(beta*8), int(t*8))])
        lam = mp.findroot(root, (z, z+mp.mpf('0.005')))
        assert 0 < lam < 1 and abs(root(lam)) < mp.mpf('1e-28')

    single = pi/2 * sig * mp.exp(E(lambda u: mp.log(mp.sinc(u))-9*u*u/8))
    Q = mp.exp(E(lambda u: mp.log(sin(2*t*u)) -
                 mp.log((1-lam)**2+4*lam*sin(t*u)**2)/2))

    def original(theta):
        y = theta/2
        d = mp.sqrt(1-b*b*sin(y)**2)
        omega = 2*mp.asin(b*sin(y))
        k = mp.sqrt(pi*h*h*tan(y)/(16*d*d))
        H = mp.exp(-9*omega**2/32)*mp.sinc(omega/2)
        wt = H*sin(omega)*sin(t*omega)*k
        return h/(pi*d*d)*mp.log(wt/abs(mp.exp(1j*t*omega)-lam))

    original_value = mp.sqrt(pi/h)*mp.exp(mp.quad(original,[0,pi/2,pi]))
    error = abs(original_value - single*Q)
    assert error < mp.mpf('1e-28') and 0 < Q < 1
    print(*(mp.nstr(x, 16) for x in (beta, t, lam, single, Q, single*Q)),
          mp.nstr(error, 4))


if __name__ == '__main__':
    print("B/pi t lambda single Q dual absolute_difference")
    for beta in (one/2, 3*one/4, 7*one/8):
        for t in (one/4, one/2):
            example(beta, t)
