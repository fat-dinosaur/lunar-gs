"""Two-world witnesses. i+d convention, no boundary extension or fitted data."""
import cmath
import math
from math import cos, erf, exp, fsum, pi, sin, sqrt, tan

SIGMA = 0.75
TOL = 2e-12
N = 128


def require(ok):
    if not ok:
        raise ArithmeticError("witness or cross-check failed")


def h(w):
    return exp(-0.5*(SIGMA*w)**2)*sin(w/2)/(w/2) if w else 1.0


def kernel(u):
    s = sqrt(2)*SIGMA
    return 0.5*(erf((u+0.5)/s)-erf((u-0.5)/s))


GRID = [(j/N, kernel(j/N)/N) for j in range(-8*N, 8*N+1)]


def radiance(modes, x):
    # An infinite harmonic series in the exact null space of pixel integration.
    ripple = 2*sin(2*pi*x)/(5-4*cos(2*pi*x))
    return 0.5 + .001*ripple + sum((a*cmath.exp(1j*w*x)).real for w, a in modes)


def physical(modes, x):
    return fsum(weight*radiance(modes, x-u) for u, weight in GRID)


def optical(modes, x):
    return 0.5 + sum((a*h(w)*cmath.exp(1j*w*x)).real for w, a in modes)


def pair(v, y, b):
    return [(w, a/h(w)) for w, a in ((v+pi, (y-1j*b)/2), (v-pi, (y+1j*b)/2))]


def wide(d, same_frames):
    # ν=0 is collapsed to one real cosine with arbitrary phase.
    y, v, r = .011, .18, -.0003j
    if same_frames:
        b = y*tan(pi*d/2)
    else:
        require(.4 <= abs(d) <= .5)
        b = -y/tan(pi*d/2)
    br = r*((cmath.exp(-1j*v*d)-cos(pi*d))/sin(pi*d) if d else -1j*v/pi)
    return [(pi, (y-1j*b)/h(pi))]+pair(v, r, br)


def one_field():
    v, r = .5, -.003j
    return [(pi, .014/h(pi))]+pair(v, r, -1j*tan(v/4)*r)


def close(d, w, a):
    y = -1j*a*h(w)
    b = y*(cmath.exp(1j*w*(.4-d))-1)/(cmath.exp(-2j*pi*d)-1)
    return [(w, (y-b)/h(w)), (w-2*pi, b/h(w-2*pi))]


def at(modes, d, m, forward):
    return [[forward(modes, i+offset) for i in range(-m, m+1)] for offset in (0, d)]


def distance(a, b):
    return max(abs(x-y) for aa, bb in zip(a, b, strict=True)
               for x, y in zip(aa, bb, strict=True))


def stats(frames):
    y, z = frames
    def summary(frame):
        m = len(frame)//2
        diffs = [abs(a-b) for a, b in zip(frame, frame[1:])]
        return {"min_step": min(diffs), "max_step": max(diffs),
                "centered_modulus": abs(frame[m+1]-frame[m-1])/2}
    return {"y": summary(y), "z": summary(z),
            "max_frame_difference": max(abs(a-b) for a, b in zip(y, z, strict=True))}


def check(worlds, expected, control=False):
    budget = residual = reverse = 0.0
    for d, modes in worlds:
        budget = max(budget, .001+sum(abs(a) for _, a in modes))
        require(budget < .5)
        for m in (4, 8):
            target = [[expected(i, k) for i in range(-m, m+1)] for k in (0, 1)]
            residual = max(residual, distance(target, at(modes, d, m, optical)),
                           distance(target, at(modes, d, m, physical)))
            reverse = max(reverse, distance(target, at(modes, -d, m, optical)))
            require(math.isfinite(residual) and residual <= TOL)
    if control:
        require(reverse > .01)
    return {"budget_max": budget, "error_max": residual,
            "reversed_error_max": reverse, "m8": stats(target)}


def examples():
    results = {}
    for same, ds in ((False, [-.5, -.45, -.4, .4, .45, .5]),
                     (True, [-.5, -.25, 0., .25, .5])):
        def alternating(i, k):
            a = .011 if same or k == 0 else -.011
            return .5 + (-1)**i*(a+.0003*sin(.18*i))

        rec = check([(d, wide(d, same)) for d in ds], alternating, control=not same)
        require(min(rec["m8"][k]["min_step"] for k in ("y", "z")) > .02)
        results["all_d" if same else "opposite"] = rec

    def fixed(i, k):
        y = .014 + .003*sin(.5*i)
        z = cos(pi/4)*(.014 + .003*sin(.5*i)/cos(.125))
        return .5 + (-1)**i*(z if k else y)

    results["fixed_f"] = check([(d, one_field()) for d in (-.25, .25)], fixed)
    for w, a, d1 in ((1.57, .44, .3999), (2.51, .38, .39)):
        def expected(i, k):
            return .5 + a*h(w)*sin(w*(i+.4*k))

        results[f"close_{d1}"] = check([(d, close(d, w, a)) for d in (.4, d1)],
                                        expected, control=True)
    return results


if __name__ == "__main__":
    import json
    from limits import bounds
    from joint import joint_bounds

    print(json.dumps({"examples": examples(), "bounds": bounds(),
                      "joint": joint_bounds()}, indent=2, allow_nan=False))
