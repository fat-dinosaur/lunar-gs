"""R117. Exact finite checks of signs and integral identities, no files or samples."""
from fractions import Fraction as Q
from math import comb


def same(a, b):
    if a != b:
        raise ArithmeticError((a, b))


def mul(p, q):
    r = [Q(0)] * (len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            r[i+j] += x*y
    return r


def shift(p, x):
    """Ascending coefficients of p(z+x)."""
    return [sum(c*comb(i, j)*x**(i-j) for i, c in enumerate(p) if i >= j)
            for j in range(len(p))]


def integral(p, poles):
    """Integral p(t^2) / prod(t^2+a^2) dt/pi by repeated partial fractions."""
    if len(p) > len(poles):
        raise ValueError("nonintegrable rational function")
    total = Q(0)
    for a in sorted(set(poles)):
        order = poles.count(a)
        other = [Q(1)]
        for b in poles:
            if b != a:
                other = mul(other, [b*b, 1])
        num, den = shift(p, -a*a), shift(other, -a*a)
        series = []
        for n in range(order):
            c = num[n] if n < len(num) else Q(0)
            c -= sum(den[j]*series[n-j] for j in range(1, min(n+1, len(den))))
            series.append(c/den[0])
            # Integral of (t^2+a^2)^(-1-k), divided by pi.
            k = order-1-n
            total += series[n]*comb(2*k, k)/(4**k*a**(2*k+1))
    return total


def run():
    values = list(map(Q, ("1/150", "1/3", "1", "2", "19/4", "100")))
    for L in values:
        for a in values:
            same(integral([L*L*a*a], [L, a]), a*L/(a+L))
            # Loss integrand, written directly before decomposing the cube.
            p = [Q(0), a**6, 3*a**4, 3*a**2]
            loss = integral(p, [L, a, a, a])
            r = a/(L+a)
            same(loss, a*(3*r-Q(11, 8)*r**2+r**3/4))
            # Coefficient of 1/L in the lower bound from SECOND.md.
            # Use z=1/L and multiply by J_a^-1=(1+az)^6 first.
            c = L
            inverse = [comb(6, j)*a**j for j in range(7)]
            rhs = mul([c-6*a, 3*a*a], inverse)
            same(rhs[0]+inverse[1], c)
            same(rhs[1]+inverse[2], c*c/2-18*(a-c/6)**2)
    for h in values[:2]:
        q = (1-h)/(1+h)
        same((1-q)/(1+q), h)
        same((1-(1-h*h))/24/(h*h/8), Q(1, 3))
        for n in range(2, 19):
            k = Q(n*n)
            L = Q(n)
            value = integral([L*L*(2*k/h)**2], [L, 2*k/h])
            same(value-L, -h/(2+h/n))
    print("36 Poisson, 36 loss and 36 second-order identities passed")
    print("34 growing-L checks passed, difference = -h/(2+h/n)")


if __name__ == "__main__":
    run()
