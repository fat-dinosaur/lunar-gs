"""Exact fixed-point certificate for the transition filter. See TRANSFER.md."""
from math import comb, factorial, isqrt

BITS = 6200
S = 1 << BITS
ORDER = 1100
CUT = 40
SMALL = 1 << 80


def initial():
    """U(0), U'(0), U''(0), followed by four temporary zero states."""
    digits = 18000
    scale = 1 << digits

    def atan(n):
        total = 0
        power = n
        j = 0
        while power < scale:
            total += (-1)**j * (scale // ((2*j + 1) * power))
            power *= n*n
            j += 1
        return total

    pi = 16 * atan(5) - 4 * atan(239)
    denominator = isqrt(pi * scale)
    term = scale
    sums = [0, 0, 0]
    for n in range(22000):
        for j in range(3):
            sums[j] += term // (6*n + 2*j + 3)
        term = (-15625 * term) // (3 * (n+1))
    return [(S * sums[j] * [2, 1, -1][j] * 5**(2*j+3)) // denominator
            for j in range(3)] + [0]*4


def advance(values, x2, sign, check):
    """Taylor coefficients in u for x=(x2+sign*u)/2, 0<=u<=1."""
    assert max(map(abs, values)) <= S << 100
    u, v, w, y, z, a, b = values
    total = values[:]
    prev = 0
    low = []
    tail = 0
    for n in range(ORDER+1):
        if check:
            coeff = 100*u + 4*y + 78*z - 40*a + 15*b
            if n <= CUT:
                low.append(coeff >> (BITS-80))
            else:
                tail += abs(coeff)
        if n == ORDER:
            break
        k = n+1
        u, v, w, y, z, a, b, prev = (
            (sign*v)//(2*k),
            (sign*w)//(2*k),
            (-sign*(x2*v + 3*u) - prev)//(4*k),
            (sign*(5*u-3*y))//(10*k),
            (sign*(5*y-3*z))//(10*k),
            (sign*(5*z-3*a))//(10*k),
            (sign*(5*a-3*b))//(10*k),
            v,
        )
        total[0] += u
        total[1] += v
        total[2] += w
        total[3] += y
        total[4] += z
        total[5] += a
        total[6] += b
    if check:
        allowance = (9999 * SMALL)//100 - (tail >> (BITS-80)) - (CUT+2)
        assert allowance > 0
        hull(low, allowance, x2)
    return total


def hull(coeff, allowance, x2):
    """Bernstein convex hull; split dyadically when necessary."""
    d = len(coeff)-1
    f = factorial(d)
    v = [a * (f // comb(d, j)) for j, a in enumerate(coeff)]
    controls = [sum(comb(k, j)*v[j] for j in range(k+1)) for k in range(d+1)]

    def visit(row, budget, depth):
        if max(map(abs, row)) <= budget:
            return
        assert depth < 12, (x2, depth)
        left, right = [], []
        for j in range(d+1):
            left.append(row[0] << (d-j))
            right.append(row[-1] << (d-j))
            row = [x+y for x, y in zip(row, row[1:])]
        visit(left, budget << d, depth+1)
        visit(right[::-1], budget << d, depth+1)

    visit(controls, allowance*f, 0)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    state = initial()
    for n in range(0, -120, -1):
        state = advance(state, n, -1, False)
    state[3:] = [0]*4
    for n in range(-120, 200):
        state = advance(state, n, 1, n >= -16)
    print("PASS: 216 intervals covering [-8,100], polynomial bound 0.9999")


if __name__ == "__main__":
    main()
