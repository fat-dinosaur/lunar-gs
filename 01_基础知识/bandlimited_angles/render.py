"""E023 extension. Finite trigonometric witnesses, high precision diagnostics only."""
from functools import lru_cache
import json
from mpmath import mp

mp.dps = 110


def check(ok):
    if not ok:
        raise ArithmeticError("rendering check failed")


def H(x):
    return mp.exp(-9*x*x/32)*mp.sinc(x/2)


def select(A, y):
    # Complete pivoting for a wide system, all non-pivot columns fixed to zero.
    n, m = len(A), len(A[0])
    cols = list(range(m))
    aug = [row+[t] for row, t in zip(A, y, strict=True)]
    for k in range(n):
        _, i, j = max((abs(aug[r][c]), r, c) for r in range(k, n) for c in range(k, m))
        aug[k], aug[i] = aug[i], aug[k]
        for row in aug:
            row[k], row[j] = row[j], row[k]
        cols[k], cols[j] = cols[j], cols[k]
        pivot = aug[k][k]
        check(abs(pivot) > mp.mpf("1e-90"))
        for j in range(k+1, m+1):
            aug[k][j] /= pivot
        for i in range(n):
            if i == k:
                continue
            f = aug[i][k]
            for j in range(k+1, m+1):
                aug[i][j] -= f*aug[k][j]
    solution = [mp.zero]*m
    for i in range(n):
        solution[cols[i]] = aug[i][-1]
    return solution


@lru_cache(maxsize=32)
def axis(B, k, R, a, b, sign):
    ell = 2*k+1
    r = (a+b)/2
    delta = abs(a-b)/2
    w = 2*mp.pi/ell
    def deriv(x):
        return sign*mp.sqrt(2)*mp.cos(w*x)
    def sample(n):
        return sign*mp.sqrt(2)*mp.sin(w*n)/mp.sin(w)
    positions = sorted({i+t for i in range(-k, k+1) for t in (mp.zero, a, b)})
    labels = [(x, 1, deriv(x)) for x in positions]
    for i in range(-k-1, k+2):
        labels.append((mp.mpf(i), 0, sample(i)))
        if a*b != 0 and delta < mp.mpf(".5"):
            labels.append((i+max(a, b), 0, sample(i)+1))
    n = len(labels)
    if delta == 0:
        # No equality constraints along this axis.
        freq = [j*B/(2*n) for j in range(1, n+1)]
        basis = [[mp.one if k == j else mp.zero for k in range(n)]
                 for j in range(n)]
        sin_coeffs = cos_coeffs = basis
    else:
        N = R+k+2
        p = 2*len(set(x for x, _, _ in labels))
        M = 4*(N+p+1)
        U = [mp.sin(B/2)**2*mp.cos(mp.pi*j/M)**2 for j in range(M//2)]+[mp.zero]
        freq = [2*mp.asin(mp.sqrt(u)) for u in U]
        weights = [u/mp.sin(delta*z) if u else mp.zero for z, u in zip(freq, U)]
        second = [-q/mp.sin(z) if z else -1/(4*delta) for z, q in zip(freq, weights)]
        cosines = [mp.cos(2*mp.pi*j/M) for j in range(M)]
        C = [[cosines[(i*j)%M]*(1 if j in (0, M//2) else 2)/M
              for j in range(M//2+1)] for i in range(N,N+p+1)]
        sin_coeffs = [[u*v for u, v in zip(row, weights, strict=True)] for row in C]
        cos_coeffs = [[u*v for u, v in zip(row, second, strict=True)] for row in C]

    @lru_cache(None)
    def waves(x, derivative):
        s, c = [], []
        for z in freq:
            u, v = mp.cos_sin((x-r)*z)
            s.append(z*u if derivative else v)
            c.append(-z*v if derivative else u)
        return s, c

    def raw(x, derivative):
        s, c = waves(x, derivative)
        return [mp.fdot(row,s) for row in sin_coeffs]+[mp.fdot(row,c) for row in cos_coeffs]

    matrix = [raw(x,j) for x,j,_ in labels]
    coef = select(matrix, [t for _, _, t in labels])
    count = len(sin_coeffs)
    S = [mp.fdot(row,coef[:count]) for row in zip(*sin_coeffs)]
    C = [mp.fdot(row,coef[count:]) for row in zip(*cos_coeffs)]
    def evaluate(x, derivative):
        s, c = waves(x, derivative)
        return mp.fdot(S,s)+mp.fdot(C,c)
    cost = mp.fsum((abs(x)+abs(y))/H(z) for x,y,z in zip(S,C,freq,strict=True))
    outer = range(-R-k,R+k+1)
    err = max(abs(evaluate(i+a,0)-evaluate(i+b,0)) for i in outer)
    fit = max(abs(evaluate(x,j)-t) for x,j,t in labels)
    check(max(err,fit)<mp.mpf("1e-10"))
    profiles = []
    for shift in (mp.zero, a, b):
        real = [evaluate(i+shift,1) for i in range(-k,k+1)]
        center = [(evaluate(i+1+shift,0)-evaluate(i-1+shift,0))/2
                  for i in range(-k,k+1)]
        profiles.append((real,center))
    return cost, err, fit, profiles


def simulate(B_pi, a, b, R, k=1):
    B = mp.mpf(B_pi)*mp.pi
    left = list(map(mp.mpf, a))
    right = list(map(mp.mpf, b))
    data = [axis(B,k,R,x,y,mp.one if x>=y else -mp.one)
            for x,y in zip(left,right,strict=True)]
    c = 1/(3*(1+sum(row[0] for row in data)))
    mismatch = sum(row[1] for row in data)
    fit = max(row[2] for row in data)
    defects = []
    count = 2*k+1
    for frame in range(3):
        for kind in (0,1):
            u,v = [row[3][frame][kind] for row in data]
            diag = [mp.fdot(s,s)/count for s in (u,v)]
            target = [int(not (frame>0 and kind==1 and abs(x-y)==1))
                      for x,y in zip(left,right,strict=True)]
            off = mp.fsum(u)*mp.fsum(v)/(count*count)
            defects.append(max(abs(off), abs(diag[0]-target[0]), abs(diag[1]-target[1])))
    check(max(defects)<mp.mpf("1e-10") and mismatch<mp.mpf("1e-10"))
    return {"B_over_pi":B_pi, "a":a, "b":b, "R":R, "k":k, "c":mp.nstr(c,12),
            "radiance_radius":mp.nstr(c*sum(row[0] for row in data),12),
            "sample_mismatch_over_c":mp.nstr(mismatch,6), "fit_max_over_c":mp.nstr(fit,6),
            "tensor_max_over_c_squared":mp.nstr(max(defects),6)}


if __name__ == "__main__":
    cases = [(".5", [".25", ".125"], ["-.125", ".25"], 4),
             (".875", [".375", "0"], ["-.25","0"], 8),
             (".5", ["0","0"], [".25","-.25"], 8),
             (".875", [".5", "0"], ["-.5","0"], 4),
             (".875", [".375", ".125"], [".125",".125"], 8)]
    print(json.dumps([simulate(*args) for args in cases], indent=2))
