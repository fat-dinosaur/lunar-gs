"""Independent signed-panel enclosures for all directional barriers (including aligned)."""
from noisy import S, I, ONE, atom, up, require, digits, show, pt, END
from bounds import at

# These rational linear functionals, but no integrator code, come from barriers.py at REV.
RATIONAL = {
    4: ([66893, 33107], [8072, -24855, 171592, -250000, 167389, 314, -88510, 25169, -7758]),
    8: ([45129, 21032, 13624, 9202, 6386, 4627],
        [1226, -3737, 24701, -27531, 38970, -57066, 86641, -165403, 112913,
         180, 180, 180, 180, 180, -12955, 3918, -1046]),
}
GRID = 256


def same(m):
    e, p = RATIONAL[m]
    require(sum(e) == 100000 and min(e) > 0 and len(e) <= m-2, "orientation support")
    b = [0]*(2*m+1)
    for j, t in enumerate(e):
        for sign in (-1, 1):
            b[m+sign*j] += (-1)**j*5*t
            b[m+sign*(j+1)] -= (-1)**j*5*t
    coeff = {}
    for i, (u, v) in enumerate(zip(b, p, strict=True)):
        coeff[2*i] = u-2*v
        coeff[2*i+1] = 2*v
    return coeff, 10**6


def filters():
    g = {}
    for j, p in enumerate([136, 3388, 1612, -136]):
        g[2*j] = (5000 if j in (1, 2) else 0)-p
        g[2*j+1] = -p
    u = {-1: 100, 1: 100, -4: 4, -2: -37, 0: -134, 2: -37, 4: 4}
    return {"frame_sum": (g, 10000), "two_steps": (u, 100), "4": same(4), "8": same(8)}


def bound(coeff, den):
    # Integer weights c/den at positions j/2. On a certified constant-sign panel,
    # use exact differences of primitive intervals. Bound only undetermined panels by interpolation.
    c = [(j*GRID//2, v) for j, v in coeff.items()]
    mass = sum(abs(v) for j, v in c)
    low, high = min(coeff)*GRID//2-13*GRID, max(coeff)*GRID//2+13*GRID
    curv = up(4*mass*S, 8*GRID**2)
    table = {j: atom(j*(S//GRID)) for j in range(low-max(coeff)*GRID//2, high-min(coeff)*GRID//2+1)}
    def sample(i, field):
        return sum((v*table[i-j][field] for j, v in c), pt(0))
    lower = upper = uncertain = 0
    a, f = sample(low, 0), sample(low, 2)
    for i in range(low+1, high+1):
        b, g = sample(i, 0), sample(i, 2)
        delta = (g-f).absolute()
        lower += delta.lo
        if min(a.lo, b.lo) > curv or max(a.hi, b.hi) < -curv:
            upper += delta.hi
        else:
            uncertain += 1
            triangle = sum(abs(v)*(table[i-j][2].hi-table[i-j-1][2].lo) for j, v in c)
            upper += min(triangle, up(a.mag()+b.mag()+2*curv, 2*GRID))
        a, f = b, g
    tail = 2*mass*at(-12*S)[0].hi
    return I(lower, upper+tail).div(den), pt(mass*S).div(den), uncertain, high-low


def screen():
    data = {}
    for name, args in filters().items():
        area, norm, uncertain, count = bound(*args)
        if name.isdigit():
            a, b = area.div(2), norm
        else:
            a, b = area, 2*norm
        top = a+pt(END)*b
        if name in ("frame_sum", "two_steps"):
            require(top.hi < (28 if name == "frame_sum" else 68)*S//1000, "alternation")
        else:
            require(a.hi < (37374 if name == "4" else 35988)*S//10**6, "aligned intercept")
            require(b.hi <= (2974010 if name == "4" else 2146232)*S//10**6, "aligned slope")
        data[name] = dict(c0=show(a, 15), c1=show(b, 15), upper_at_end=digits(top.hi, 15, True),
                          uncertain=uncertain, total=count)
    return data
