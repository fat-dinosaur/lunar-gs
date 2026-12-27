"""Artificial two-lamp model. Lower certificates only. All inequalities use exact rational arithmetic."""

from fractions import Fraction as Q
from pathlib import Path
import json

assert __debug__


def f(x):
    return Q(str(x))


def exp_lo(x):
    # e^-x, x>=0, odd Taylor polynomial has positive remainder.
    a = Q(1)
    s = a
    for j in range(1, 16):
        a *= -x / j
        s += a
    return s


def norm2(x):
    return sum(z * z for z in x)


# Central A1 vectors at k=0. See the model definition.
s = list(map(f, [".432726467623967", ".710621891590593", ".554765113728225"]))
v = list(map(f, [".356095814741958", "-.0211237861529046", ".934210659531258"]))
n2 = 63**2 + 77**2
p = 63 * s[1] - 77 * s[2]


def sqrt_bounds(x):
    assert x > 0
    lo = Q(0)
    hi = max(Q(1), x)
    for _ in range(100):
        m = (lo + hi) / 2
        if m * m > x:
            hi = m
        else:
            lo = m
    return lo, hi


A, B = sqrt_bounds(norm2(s))
assert p > 0
d1, d2 = p / (n2 * B), p / (n2 * A)
q1 = sqrt_bounds(f(".4375") / n2 - d2 * d2)[0]
q2 = sqrt_bounds(f(".4375") / n2 - d1 * d1)[1]
u, U = f(".40267"), f(".40269")
assert u < -77 * d2 + 63 * q1 < -77 * d1 + 63 * q2 < U
assert 0 < 63 * d1 + 77 * q1 < 63 * d2 + 77 * q2 < f(".525")
w, W = f(".9342"), f(".9343")
assert w * w < v[2] ** 2 / norm2(v) < W * W
assert norm2(v[:2]) < f(".357") ** 2 * norm2(v)
assert norm2(v[:2]) < f(".41") ** 2 * v[2] ** 2
assert 1 / (16 * sum(f(1) / 2**j / __import__("math").factorial(j) for j in range(7))) < f(
    ".038"
)
assert w - f(".357") * f(".038") > f(".918") and W + f(".357") * f(".038") < f(".950")


def xmin(d):
    assert 0 < d < 32
    return min(r * exp_lo((r * r + d * d) / 2048) for r in (32 - d, 32 + d)) / 512


assert xmin(Q(17)) > f(".022")
assert 2 * f(".0165") * f(".918") / (f(".424") * (f(".424") + f(".918"))) > f(".053")
assert 2 * f(".0285") * f(".950") / (f(".382") * (f(".382") + f(".950"))) / (
    1 - (f(".0285") / f(".382")) ** 2
) < f(".108")
assert f(".916") / f(".353") + f("1.30") / f("1.27") < f("3.65")
assert f("3.65") / 512 / (1 - f(".41") * f(".038")) / 8 < f(".001")
assert f(".29") * (1 + f(".41") * f(".038")) < f(".30")
assert max(abs(x - f(".59") / 8) for x in (f(".052"), f(".109"))) < f(".036")
assert f(".46") / (f(".46") + f(".918")) / (f(".353") / (f(".353") + f(".95"))) < f("1.25")
# Rational conservative upper for exp(0.04) from geometric tail after fourth power.
e4 = sum(f(".04") ** j / __import__("math").factorial(j) for j in range(5))
assert e4 + f(".04") ** 5 / 120 / (1 - f(".04") / 6) < f("1.040811")


def radiance_bounds(s):
    d = s + f(".82")
    x = xmin(d)
    # East coordinate always at least 32-d. For exp(-a), 1/(1+a) is an upper bound.
    y = min(f(".038"), d / 512 / (1 + (32 - d) ** 2 / 2048))
    low_i = U + f(".525") * y - f(".75") * x
    high_i = u - f(".525") * y + f(".75") * x
    H = min(high_i / (U * f("1.001")), high_i / (high_i + f(".950")) * (U + w) / U)
    L = max(low_i / u, low_i / (low_i + f(".918")) * (u + W) / u)
    D = min(
        f("1.5") * x / (U * f("1.001")),
        f("1.5") * x * f(".950") * (U + w) / (U * (U + f(".525") * y + f(".950")) ** 2),
    )
    return H, L, D


def margin(R, C, E, n=16):
    # translating one disk loses at most 2 R E in area, 2/pi < .637.
    assert 0 < E <= R
    alpha = f(".637") * E / R
    q = f("1.040811") * (1 + (C - 1) * alpha)
    H, L, D = radiance_bounds(R + E)

    def m(r):
        _, l, z = radiance_bounds(r)
        t = z - (q - 1) * l
        return min(t, C * t)

    base = min(0, m(R + E))
    total = base + alpha * min(0, H - C * q * L)
    for j in range(1, n + 1):
        total += ((2 * j - 1) * ((R - E) / R / n) ** 2) * (m((R - E) * j / n) - base)
    return total


radii = list(map(f, [".5", 2, 5, 8, 12, 16]))
cert = []
for C, ds in [
    ("1.2", [".08", ".34", ".82", "1.20", "1.55", "1.60"]),
    ("1.5", [".035", ".15", ".37", ".55", ".70", ".74"]),
]:
    for r, delta in zip(radii, map(f, ds), strict=True):
        half = margin(r, f(C), f(".5"))
        val = margin(r, f(C), delta)
        assert val > 0
        cert.append(
            dict(
                contrast=C,
                radius_m=float(r),
                certified_translation_m=float(delta),
                margin_floor_1e6=val * 10**6 // 1,
                half_margin_floor_1e6=half * 10**6 // 1,
            )
        )
print("certificates:", len(cert))
p = Path(__file__).resolve().with_name("bounds.json")
s = json.dumps(cert, indent=2) + "\n"
if p.exists():
    assert p.read_text("utf8") == s
else:
    with p.open("x", encoding="utf8") as file:
        file.write(s)
