"""R121. Verify integer certificates without an optimizer or floating point."""
import csv
from fractions import Fraction as F
from functools import cache
from io import StringIO
import json
from math import factorial
from pathlib import Path
import sys

S = 10**12
Q, ERR = 10**24, 1000
DIR = Path(__file__).resolve().parent


def check(ok, note):
    if not ok:
        raise ValueError(note)


def floor_grid(lo, hi):
    value = int(lo*Q)
    check(0 < lo <= hi < F(value+1, Q), "precision")
    return value


def constants():
    # pi/4 = atan(1/2) + atan(1/3). Below, 48 terms end on a negative term.
    pi = 4*sum((F(1, 2**k)+F(1, 3**k))*(-1)**j/k
               for j in range(48) for k in [2*j+1])
    p = floor_grid(pi, pi+8*F(1, 2**97*97))
    ln2 = 2*sum(F(1, k*3**k) for k in range(1, 65, 2))
    log = floor_grid(ln2, ln2+F(9, 4*65*3**65))
    return p, log


P, L = constants()
PI_HI = F(P+1, Q)


@cache
def sin_scaled(x):
    """Approximate sin(x/Q)*Q. Total error allowance includes angle reduction."""
    check(0 <= x <= 16*P, "phase range")
    y = x % (2*P)
    side = 1
    if y > P:
        y, side = 2*P-y, -1
    y = min(y, P-y)
    term = acc = y
    for j in range(1, 16):
        term = term*y*y//(Q*Q*(2*j)*(2*j+1))
        acc += (-1)**j*term
    return side*acc


@cache
def grid(N):
    return tuple(sin_scaled(j*P//N) for j in range(2*N))


def dot_sum(vec, phase):
    return sum(b*phase[k] for k, b in enumerate(vec, 1))


def peak(vec, N):
    sin = grid(N)
    # Odd periodic, so the nonnegative half-cycle suffices.
    mx = max(abs(sum(b*sin[j*k % (2*N)] for k, b in enumerate(vec, 1)))
             for j in range(N+1))
    bound = F(mx + ERR*sum(map(abs, vec)), S*Q)
    between = PI_HI**2*sum(k*k*abs(b) for k, b in enumerate(vec, 1))/(8*N*N*S)
    return max(F(1), bound+between), between


def integer_list(arr, length):
    check(isinstance(arr, list) and len(arr) == length and
          all(type(t) is int for t in arr), "bad integer array")


def enclose(row):
    r, c, j = (row[k] for k in ("R", "C", "tau2"))
    check(all(type(t) is int for t in (r, c, j)) and r in (8, 16) and
          c in (1, 2) and j in (0, 1, 3), "case")
    M, N = 12*r, 1024*r
    band = P-c*Q//r
    check(Q % r == 0 and (P+1)*r < band*(r+1), "correction bandwidth")
    el = F(j*Q, 2*(r.bit_length()-1)*(L+1))
    eu = F(j*Q, 2*(r.bit_length()-1)*L)
    check(0 <= el <= eu < 1, "noise")
    vec, alpha, beta = row["p"], row["samples"], row["grid"]
    integer_list(vec, M)
    integer_list(alpha, r)
    for pair in beta:
        integer_list(pair, 2)
        check(0 < pair[0] < N, "grid index")
    bmat = [tuple(sin_scaled(i*k*band//M) for k in range(M+1))
            for i in range(1, r+1)]
    # Lower: clip EXACT sample values; charge the unknown correction norm.
    amplitude, between = peak(vec, N)
    mag = sum(map(abs, vec))
    cost = 2*sum(max(0, F(abs(dot_sum(vec, ph))+mag*ERR, Q*S)-el)
                 for ph in bmat)
    slope = sum(k*v for k, v in enumerate(vec, 1))
    deriv = F(slope*band+min(0, slope), M*Q*S)
    lower = (deriv - PI_HI*F(r, r+1)*cost)/(amplitude+cost)
    # Upper: weights on relaxed samples and any selected continuous peak grid.
    norm = sum(map(abs, alpha)) + sum(abs(w) for i, w in beta)
    price = sum(F(abs(a), S)*(1-eu)*F(i*(band+1), 2*M*Q)**2/3
                for i, a in enumerate(alpha, 1))
    rhs = eu*F(sum(map(abs, alpha)), S) + F(sum(abs(w) for i, w in beta), S)
    sin = grid(N)
    defect = 0
    for k in range(1, M+1):
        approx = sum(a*ph[k] for a, ph in zip(alpha, bmat))
        approx += sum(w*sin[i*k % (2*N)] for i, w in beta)
        defect += abs(k*band*S-M*approx) + k*S + M*ERR*norm
    residual = 2*F(defect, M*Q*S)
    upper = rhs+price+residual
    check(0 < lower <= upper, "inconsistent bounds")
    return lower, upper, amplitude, between, cost, price, residual


def limit(c, tau2):
    # Positive series with geometric tail for exp(c).
    t = sum(F(c**j, factorial(j)) for j in range(42))
    rem = F(c**42, factorial(42))*F(43, 43-c)
    return (min(F(P, Q), F(P, Q)/(t+rem)+tau2), min(PI_HI, PI_HI/t+tau2))


def fmt(x, upper=True, places=7):
    val = x*10**places
    n = -((-val.numerator)//val.denominator) if upper else val.numerator//val.denominator
    a, b = divmod(abs(n), 10**places)
    return ("-" if n < 0 else "")+str(a)+"."+str(b).zfill(places)


def verify(data):
    check((data["degree_per_R"], data["half_per_R"], data["scale"]) == (12, 1024, S), "parameters")
    wanted = [(r, c, j) for j in (0, 1, 3) for r in (8, 16) for c in (1, 2)]
    check([(a["R"], a["C"], a["tau2"]) for a in data["rows"]] == wanted, "cases")
    out = StringIO()
    table = csv.writer(out, lineterminator="\n")
    table.writerow("R C tau lower upper width limit_lo limit_hi diff_lo diff_hi "
                   "peak_cap gap_cost correction leakage dual_error".split())
    for row, (r, c, j) in zip(data["rows"], wanted):
        lo, hi, cap, gap, corr, loss, err = enclose(row)
        t0, t1 = limit(c, j)
        table.writerow([r, c, {0:"0", 1:"0.5", 3:"1.5"}[j],
                        fmt(lo, False), fmt(hi), fmt(F(fmt(hi))-F(fmt(lo, False))), fmt(t0, False), fmt(t1),
                        fmt(lo-t1, False), fmt(hi-t0), fmt(cap), fmt(gap),
                        fmt(corr, places=13), fmt(loss), fmt(err, places=13)])
    return out.getvalue()


if __name__ == "__main__":
    result = verify(json.loads((DIR/"cert.json").read_text(encoding="utf8")))
    path = DIR/"results.csv"
    if sys.argv[1:] == ["--write"]:
        path.write_bytes(result.encode("ascii"))
    else:
        check(not sys.argv[1:], "unknown option")
        check(path.read_text(encoding="ascii") == result, "CSV mismatch")
    print(result, end="")
