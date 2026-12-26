"""R110. Integer enclosure on [-8, 100]. No data, third-party library or stored jets."""
from math import comb, isqrt

S = 1 << 6200
N = 1100
D = 40
GRID = 1 << 80
BIN = [[comb(j, i) for j in range(i, D+1)] for i in range(D+1)]


def require(test):
    if not test:
        raise ArithmeticError("enclosure failed")


def origin():
    # v up to (49/10)^2. Cancel sqrt(pi) using U(0)=sqrt(1/3).
    # Drop the common factor 2*(49/10)^3 from all three integrals.
    scale = 1 << 15000
    t = scale
    vals = [0, 0, 0]
    for n in range(17000):
        for j in range(3):
            vals[j] += t // (6*n + 2*j + 3)
        t = (-49**6*t) // (3*10**6*(n+1))
    require(vals[0] > scale // 10000 and all(0 < v < scale for v in vals))
    root = isqrt(scale**2 // 3)
    # Initial scalar coefficients for the backwards step c=-v/2.
    u = [root*S//scale]
    for j, divisor in ((1, 4), (2, 16)):
        u.append((-root*S*49**(2*j)*vals[j]) //
                 (divisor*scale*10**(2*j)*vals[0]))
    # Gamma(5/6) Gamma(7/6)=pi/3.
    require(abs(192*u[1]*u[2]-S*S) < 100*S)
    return u + [0]*4


def step(state, x2, sign, cover):
    # Scalar ODE in v, c=(x2+sign*v)/2. p=(U, sign*U'/2, U''/8, ...).
    p = state[:3]
    for n in range(N-2):
        p.append((-2*x2*(n+1)*p[n+1] - sign*(2*n+3)*p[n]) //
                 (16*(n+1)*(n+2)*(n+3)))
    end = [sum(p), sum(i*u for i, u in enumerate(p)),
           sum(i*(i-1)//2*u for i, u in enumerate(p))]
    if cover:
        poly = [100*u for u in p]
    previous = p
    for value, weight in zip(state[3:], (4, 78, -40, 15), strict=True):
        row = [value]
        for n in range(N):
            row.append(sign*(5*previous[n]-3*row[n]) // (10*(n+1)))
        end.append(sum(row))
        if cover:
            poly = [u + weight*w for u, w in zip(poly, row, strict=True)]
        previous = row
    if cover:
        return end, poly
    return end, None


def translate(p, sign):
    # Coefficients of 2^D P((v+sign)/2), v in [-1,1].
    row = [(x << (D-i)) * sign**i for i, x in enumerate(p)]
    return [sign**i * sum(w*x for w, x in zip(binrow, row[i:], strict=True))
            for i, binrow in enumerate(BIN)]


def count(p, budget, depth):
    if sum(map(abs, p)) <= budget:
        return 1, depth
    require(depth < 12)
    left, dl = count(translate(p, -1), budget << D, depth+1)
    right, dr = count(translate(p, 1), budget << D, depth+1)
    return left+right, max(dl, dr)


def enclose(poly):
    # All values scaled by 100. Budget rounded inward.
    p = [v*GRID//S for v in poly[:D+1]]
    omitted = (sum(map(abs, poly[D+1:]))*GRID+S-1)//S
    cap = (9999*GRID//100) - omitted - (D+1)
    require(cap > 0)
    leaves, depth = count(translate(p, 1), cap << D, 0)
    return leaves, depth, omitted


def main():
    state = origin()
    leaves = depth = tail = cells = peak = 0
    for sign, indices in ((-1, range(0, -120, -1)), (1, range(-120, 200))):
        if sign == 1:
            state = [state[0], -state[1], state[2]] + [0]*4
        for x2 in indices:
            bound = max(abs(x)*m for x, m in zip(state, (1, 2, 8, 1, 1, 1, 1), strict=True))
            peak = max(peak, bound)
            require(bound <= S << 100)
            state, poly = step(state, x2, sign, sign == 1 and x2 >= -16)
            if poly is not None:
                n, d, t = enclose(poly)
                cells += 1
                leaves += n
                depth, tail = max(depth, d), max(tail, t)
    require(cells == 216)
    print("cells", cells, "leaves", leaves, "max depth", depth)
    print("max ceil(2^80 * sum |tail of 100 U_H|)", tail)
    print("max ceil(starting state magnitude)", (peak+S-1)//S)
    print("integer polynomial bound <= 9999/10000")


if __name__ == "__main__":
    main()
