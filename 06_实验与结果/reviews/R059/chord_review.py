"""R059. Enclose the two signed sides with integer polynomial sign tests, no square roots."""
from math import exp, erf, sin, cos, sqrt
from itertools import product
from review import require

Q = 2**40


def root_bracket(a, b, c, lower, upper):
    """Clip [lower,upper] by outward *rounded* roots, including tangencies."""
    require(a > 0, "quadratic")
    # P(k) = a k² + b Q k + c Q². Work with the two branches around the vertex.
    v, w = b*Q, c*Q*Q
    if v*v < 4*a*w:
        return None

    def left(k):
        return 2*a*k+v <= 0 and (a*k+v)*k+w >= 0

    def right(k):
        return 2*a*k+v >= 0 and (a*k+v)*k+w >= 0

    # Keep a grid endpoint if the true root is less than one tick beyond it.
    if left(upper+1) or right(lower-1):
        return None
    if left(lower+1):
        lo, hi = lower+1, upper+1
        while hi-lo > 1:
            k = (lo+hi)//2
            if left(k):
                lo = k
            else:
                hi = k
        lower = lo
    if right(upper-1):
        lo, hi = lower-1, upper-1
        while hi-lo > 1:
            k = (lo+hi)//2
            if right(k):
                hi = k
            else:
                lo = k
        upper = hi
    return (lower, upper) if lower <= upper else None


def independent(y, z, eps):
    require(len(y) == len(z) and len(y) in (9, 17) and eps in (2**-10, 2**-28), "input")
    ratios = [float(x).as_integer_ratio() for x in (*y, *z, eps)]
    scale = max(16, max(b for _, b in ratios))  # all denominators are powers of two
    values = [a*(scale//b) for a, b in ratios]
    e, r = values.pop(), scale*7//16
    n = len(y)
    Y, Z = values[:n], values[n:]
    collection = []
    # Reversing both arrays maps negative displacement into positive displacement.
    for sign in (1, -1):
        u, v = Y[::sign], Z[::sign]
        bounds = 0, Q//2
        for i in range(n-1):
            triples = ((u[i], u[i+1], v[i]), (v[i+1], v[i], u[i+1]))
            for start, end, target in triples:
                delta, slope = target-start, end-start
                for p, q in ((-slope, delta), (slope, -delta)):
                    bounds = root_bracket(r, p-r, q-2*e, *bounds)
                    if bounds is None:
                        break
                if bounds is None:
                    break
            if bounds is None:
                break
        if bounds is not None:
            collection.extend(sign*k for k in bounds)
    require(collection, "no surviving side")
    return min(collection)/Q, max(collection)/Q


def response(x):
    # Unit step blurred by Gaussian then a box.
    def primitive(t):
        v = t/.75
        return t*(1+erf(v/sqrt(2)))/2+.75*exp(-v*v/2)/sqrt(2*3.141592653589793)
    return .1+.8*(primitive(x+.5)-primitive(x-.5))


def wave(frequency):
    gain = .45*exp(-.5*(.75*frequency)**2)*sin(frequency/2)/(frequency/2)
    return lambda x: .5+gain*cos(frequency*x+.31)


def check_examples(baseline):
    def try_one(fn, y, z, eps):
        try:
            return fn(y, z, eps)
        except ValueError:
            return None

    runs = directions = whole = 0
    sources = (lambda x: .5, response, lambda x: 1-response(x), wave(.7), wave(3.5), wave(8.5))
    for field, m, eps, shift, perturb in product(sources, (4, 8), (2**-10, 2**-28),
                                                 (-.5, -.375, -.125, -1/64, 0, 1/64, .125, .375, .5),
                                                 (0, -1, 1)):
        x = range(-m, m+1)
        y = [field(i)+(.75*eps*perturb)*(-1)**i for i in x]
        z = [field(i+shift)-(.75*eps*perturb)*(-1)**i for i in x]
        interval = independent(y, z, eps)
        require(interval == baseline(y, z, eps), "chord agreement")
        require(interval[0] <= shift <= interval[1], "lost constructed truth")
        directions += int(not interval[0] <= 0 <= interval[1])
        whole += int(interval == (-.5, .5))
        runs += 1
    adversarial = 0
    for p, m in product(range(1, 25), (4, 8)):
        y = [((i*p+7) % 31)/32 for i in range(2*m+1)]
        z = [((13*i+p) % 17)/32 for i in range(2*m+1)]
        require(try_one(independent, y, z, 2**-10) == try_one(baseline, y, z, 2**-10), "adversarial")
        adversarial += 1
    return dict(constructed=runs, strict=directions, full=whole, other_pairs=adversarial)
