"""Positive point/box contrast, and counterexamples in a common phase-response class."""
from scene import n, I, D, norm, dot, minus, endpoints, BOX, A1, FIXED, SOLUTIONS

L = n(".002")
BETA = n(".18")
TAU = n(".038")


def absolute(z):
    return I(max(0, z.lo, -z.hi), max(-z.lo, z.hi))


def points(cam):
    contrasts, gaps = {}, {}
    for sign in (1, -1):
        vals, distance = [], n(0)
        for x in (32, -32):
            x1, m1 = A1.ray((n(x), n(0)), sign)
            x2, m2 = cam.ray((n(x), n(0)), sign)
            vals.append(A1.ell(m1)-cam.ell(m2))
            if cam is not FIXED:
                distance += norm(minus(x1, x2))
        contrasts[sign], gaps[sign] = vals[0]-vals[1], distance
    (contrasts[1]+contrasts[-1]).bound("-.0000001", ".0000001")
    return contrasts[1], gaps[1]


def support(cam, sign):
    # Reference ray in a 0.35 m half-box around (+/-32,0), signed by m_E.
    dx, dy = (n(".35")+2*absolute(x) for x in cam.a)
    left, right = 32-dx, 32+dx
    hmax = 2*(-left**2/2048).exp()
    lo = min((x*(-(x*x+dy*dy)/2048).exp()/512).lo for x in (left, right))
    hi = (n(32)*n("-.5").exp()/512).hi
    mh = (dy*hmax/1024).hi
    return cam.ell((I(lo, hi)*sign, I(-mh, mh))), norm(cam.a)*hmax


def box(cam):
    def rows(r):
        return [absolute(x)+absolute(y) for x, y in (r[:2], r[2:])]
    for g in BOX:
        for t in rows(g):
            t.bound(0, ".70")
    sep = norm(rows(minus(*BOX)))/2 if cam is not FIXED else n(0)
    near, far = [], []
    for sign in (1, -1):
        l1, d1 = support(A1, sign)
        l2, d2 = support(cam, sign)
        near.append(l1-l2)
        far.append(sep+d1+d2 if cam is not FIXED else n(0))
    bound = endpoints(near[0]-near[1])[0]
    return bound, sum(far), 2*sep


def summary():
    data = {}
    for key, cam in SOLUTIONS.items():
        c, dist = points(cam)
        bulb, length, flat = box(cam)
        # Exact equality by construction on the two axial branches.
        gap = n(0) if key in ("weak", "strong") else absolute(cam.phase-A1.phase)
        spatial = gap*BETA
        p_margin = c-dist*L-2*spatial-n(".08")
        b_margin = bulb-(length+flat)*L-2*spatial-n(".08")
        if key in ("near", "strong"):
            assert min(p_margin.lo, b_margin.lo) > 0
        data[key] = dict(sE=cam.s[0], sN=cam.s[1], sU=cam.s[2], phase_rad=cam.phase,
                         phase_diff_rad=gap, signed_C=c, distance=dist, box_floor=bulb,
                         box_distance=length, flat_distance=flat, point_margin=p_margin,
                         box_margin=b_margin, box_flat_limit=n(".04")+spatial+flat*L,
                         box_relief_floor=bulb-length*L-spatial-n(".04"))
    data["reference"] = dict(phase_rad=A1.phase)
    return data


def rem(cam):
    def r(x):
        y = TAU*norm(x)
        return y*y/(2*(1-y))
    return r(cam.u)+r(cam.b)


def failures():
    # First-order cancellation as an explicit material. No fitting to sampled pixels.
    delta = norm(minus(FIXED.c, A1.c))
    lipschitz = (norm(A1.c)/512).bound(0, ".00168")
    oscillation = (n("1.6")*TAU*delta/(FIXED.phase-A1.phase)).bound(0, ".18")
    err = (rem(FIXED)+n(".2")*TAU*delta).bound(0, ".0182")
    weak = SOLUTIONS["weak"]
    slope = (norm(tuple(x+y for x, y in zip(weak.c, A1.c)))/1024).bound(0, ".002")
    left = TAU*norm(minus(weak.c, A1.c))/2
    return dict(fixed_L=lipschitz, fixed_B=oscillation, fixed_first=rem(A1).bound(0, ".003"),
                fixed_second=err, weak_L=slope, weak_first=(left+rem(A1)).bound(0, ".008"),
                weak_second=(left+rem(weak)).bound(0, ".008"))


if __name__ == "__main__":
    for key, row in {**summary(), "failures": failures()}.items():
        print(key, {k: round(x.lo/D, 9) for k, x in row.items()})
