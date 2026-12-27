"""A1, same camera, original and redesigned illuminations. LS or Lambert."""
from itertools import product
from scalar import D, S, V, OLD, I, number, dot


def light():
    n = 63**2+77**2
    c = 63*S[1]-77*S[2]
    d = (number("0.4375")*n-c*c).sqrt()
    out = number("-.75"), (63*c+77*d)/n, (-77*c+63*d)/n
    dot(out, out).bound(".999999999999", "1.000000000001")
    (63*out[1]-77*out[2]-c).bound("-.000001", ".000001")
    out[2].bound(".402", ".403")
    return out


NEW = light()


def ray(x, y, sign, it=12):
    # Contraction on the signed interval between zero and the apex.
    x, y = number(x), number(y)
    z = I(min(0, 2*sign*D), max(0, 2*sign*D))
    a, b = V[0]/V[2], V[1]/V[2]
    for _ in range(it if sign else 0):
        u, w = x+a*z, y+b*z
        z = (-(u*u+w*w)/2048).exp()*(2*sign)
    u, w = x+a*z, y+b*z
    return u, w, (u*z/1024, w*z/1024)


def ratio(a, b, t, ls):
    return a*(b+t)/(b*(a+t)) if ls else a/b


def points(second, ls=True):
    values = []
    for sign in (1, 0, -1):
        ratios = []
        for x in (32, -32):
            m = ray(x, 0, sign)[2]
            vals = [s[2]+dot(s[:2], m) for s in (S, second, V)]
            ratios.append(ratio(*vals, ls).log())
        values.append((ratios[0], ratios[0]-ratios[1]))
    return dict(east_plus=values[0][0], east_flat=values[1][0], east_minus=values[2][0],
                D_plus=values[0][1], D_flat=values[1][1], D_minus=values[2][1])


def ends(x):
    return I(x.lo, x.lo), I(x.hi, x.hi)


def footprint(width, second, ls=True):
    # width is a half-width in reference-plane metres. Account for relief as well.
    ex, ny = number(width)+2*V[0]/V[2], number(width)-2*V[1]/V[2]
    xs = (32-ex, 32+ex)
    # x exp(-x^2/2048) has its maximum at x=32.
    l = min((x*(-(x*x+ny*ny)/2048).exp()/512).lo for x in xs)
    h = (32*number("-.5").exp()/512).hi
    t = (ny*(-xs[0]**2/2048).exp()/512).hi
    intervals = []
    light_sums = []
    for sign in (1, -1):
        m = I(l, h)*sign, I(-t, t)
        a, b, e = [s[2]+dot(s[:2], m) for s in (S, second, V)]
        for v in (a, b, e):
            v.bound(".35", 1)
        # Each partial derivative has constant sign if the other two are held fixed.
        logs = [ratio(*vals, ls).log() for vals in product(*map(ends, (a, b, e)))]
        intervals.append(I(min(i.lo for i in logs), max(i.hi for i in logs)))
        norm = I(D, (1+number(".038")**2).sqrt().hi)
        light_sums.append(((a+e)/norm, (b+e)/norm))
    if second is NEW:
        assert light_sums[0][0].lo > light_sums[1][0].hi
        assert light_sums[0][1].hi < light_sums[1][1].lo
    pos, neg = intervals
    base = ratio(S[2], second[2], V[2], ls).log()
    return dict(pos_min=ends(pos)[0], neg_max=ends(neg)[1],
                gap=ends(pos-neg)[0], east_above=ends(pos-base)[0], east_below=ends(base-neg)[0])


def results():
    rows = {}
    for name, s in (("mirror", OLD[1]), ("design", NEW)):
        for ls in (True, False):
            key = name+("_LS" if ls else "_Lambert")
            rows[key+"_points"] = points(s, ls)
            for width in (".34", "4"):
                rows[key+"_"+width] = footprint(width, s, ls)
    rows["sun"] = dict(E=NEW[0], N=NEW[1], U=NEW[2])
    return rows


if __name__ == "__main__":
    for key, row in results().items():
        print(key, {k: v.lo/D for k, v in row.items()})
