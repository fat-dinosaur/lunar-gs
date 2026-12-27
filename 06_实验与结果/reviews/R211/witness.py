"""Evaluate the explicit .35 witness in physical coordinates; no per-read gain."""
from model import (n, EPS, D1, A3, SUN, VIEW, V3, CAM, OLD, dot, sub, mul,
                   light, flat, photo, factors, target, absolute, largest)
from bands import intersect

LIGHT = (*SUN, light(n(".35")))
SIGHT = (*VIEW, V3)
OLD_AND_NEW = (*OLD, factors(LIGHT[-1], V3))
LO, HI = flat(n(".35"))
CENTER, SCALE = n("-.0037"), n(".084")
MID = (LO+HI)/2
FLAT_GAIN = (CENTER-MID).exp()


def construction(x):
    """x on hill corresponds to u on plane along the third camera."""
    z = 2*(-dot(x, x)/2048).exp()
    m = mul(z/1024, x)
    q = [sub(x, mul(z, a)) for a in CAM]
    t = [target(y)-photo(pair, m) for y, pair in zip(q, OLD_AND_NEW)]
    old_center = (t[0]+t[1])/2
    xi = (old_center-t[2]-CENTER)/SCALE
    xi.bound("-1", "1")
    bh = (old_center-n(".0092")*xi).exp()
    mix = ((MID+n(".056")*xi).exp()-LO.exp())/(HI.exp()-LO.exp())
    mix.bound(".025", ".972")
    baseline = target(q[2])
    ao = (1-mix)*(baseline-EPS).exp()/D1
    bo = mix*(baseline+EPS).exp()
    return bh, ao, bo, m


def ray(u, j):
    """Raw physical irradiances and common target at a given ray."""
    x, _ = intersect(u, CAM[j], 1)
    bh, _, _, m = construction(x)
    x3, _ = intersect(u, A3, 1) if j != 2 else (x, None)
    _, ao, bo, _ = construction(x3)
    s, v = LIGHT[j], SIGHT[j]
    i = s[2]+dot(s[:2], m)
    e = v[2]+dot(v[:2], m)
    hill = bh*i/(i+e)
    plane = ao*s[2]+bo*s[2]/(s[2]+v[2])
    if j == 2:
        plane *= FLAT_GAIN
        common = (hill*plane).sqrt()
    else:
        common = target(u).exp()*s[2]/(s[2]+v[2])
    for val in (hill, plane):
        (val/common).log().bound("-.01", ".01")
    return {"H": hill, "O": plane, "Y": common}


def samples():
    # A finite diagnostic independent of the analytic bound over the continuum.
    result = {}
    rays = [(-64, 64), (64, -64), (-32, 1), (32, -4), (0, 0), (-14, -21), (37, 51)]
    for j in range(3):
        readings = [ray((n(x), n(y)), j) for x, y in rays]
        weights = (2, 1, 3, 7, 4, 1, 2)
        aggregate = {key: sum(w*r[key] for w, r in zip(weights, readings))/sum(weights)
                     for key in readings[0]}
        result["view"+str(j+1)] = dict(**aggregate,
            err_h=largest(*(absolute((r["H"]/r["Y"]).log()) for r in [aggregate, *readings])),
            err_o=largest(*(absolute((r["O"]/r["Y"]).log()) for r in [aggregate, *readings])))
    return result


if __name__ == "__main__":
    print(samples())
