"""Independent scalar identities. No autograd, no array rendering, no PSF."""
import math


def kernel(x, w, z, angle):
    """Column mass and slope on a fixed set of deposited samples."""
    a = math.radians(angle)
    c, s, center = math.cos(a), math.sin(a), (w-1)/2
    mass = deriv = 0.
    for k in range(w):
        u = center+(k-center)*c-z*s
        if abs(round(u)-x) <= 2:
            v = math.exp(-.5*((u-x)/(.5*c))**2)
            mass += v
            deriv += v*(u-x)*s/(.5*c)**2
    return mass, deriv


def vertical(y, h):
    norm = sum(math.exp(-2*i*i) for i in range(-2, 3))
    return [math.exp(-2*(i-y)**2)/norm if abs(i-y) <= 2 else 0. for i in range(h)]


def slopes(x, y, w, g, d, z, angle):
    """Derivatives per height-grid unit for a common reference plane."""
    k, dk = kernel(x, w, z, angle)
    v = vertical(y, len(g))
    T = k*sum(v)
    mean = sum(a*b for a, b in zip(v, g))/sum(v)

    def cov(u):
        return sum(a*(b-mean)*c for a, b, c in zip(v, g, u))/sum(v)

    D = cov(d)
    space = D*dk/k
    fraction = (z-.5) % 1.
    if fraction == 0.:
        a = T/(-math.expm1(-T))-1
        b = T/math.expm1(T)-1
        pos, neg = cov([max(0., t) for t in d]), cov([max(0., -t) for t in d])
        right = space+a*pos+b*neg
        left = space-a*neg-b*pos
        graph = space-b*D
    else:
        B = math.expm1(-fraction*T)/math.expm1(-T)
        left = right = graph = space+D*(B-fraction)/(fraction*(1-fraction))
    return dict(T=T, covariance=D, Kprime_over_K=dk/k, horizontal=space,
                left=left, right=right, central=(left+right)/2, autograd=graph)


def compose(x, y, w, g, heights, angle, *, reverse=False):
    """Exact absorption without ratio approximation or denominator floor."""
    v = vertical(y, len(g))
    masses = [a*kernel(x, w, z, angle)[0] for a, z in zip(v, heights)]
    T = sum(masses)
    if T <= 0:
        raise ValueError("empty support")
    bins = {}
    for a, z, gray in zip(masses, heights, g):
        k = math.floor(z-.5)
        f = z-.5-k
        for j, p in ((k, 1-f), (k+1, f)):
            mass, energy = bins.get(j, (0., 0.))
            bins[j] = mass+a*p, energy+a*p*gray
    raw, prefix = 0., 0.
    for j in sorted(bins, reverse=not reverse):
        m, e = bins[j]
        if m:
            raw += math.exp(-prefix)*(-math.expm1(-m))*e/m
            prefix += m
    alpha = -math.expm1(-T)
    return dict(T=T, alpha=alpha, raw=raw, normal=raw/alpha,
                mass_mean=sum(a*b for a, b in zip(masses, g))/T)
