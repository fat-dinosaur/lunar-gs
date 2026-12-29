"""R299. 全部运算用分数。执行时只向标准输出写结果。"""
from fractions import Fraction as F
import json

CASES = [
    ("square", "1.1", "1.001", ".0999", "10/21"),
    ("square", "1.5", "1.02", ".4999", "2/5"),
    ("square", "2", "1.058", ".9999", "1/3"),
    ("square", "2.4", "1.071", "1.366", ".268"),
    ("four", "2.2", "1.074", "1.1999", "1/3"),
    ("four", "2.3", "1.077", "1.2247", "1/3"),
    ("three", "2.414", "1.078", "1.4139", "1/2"),
]


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def floor_decimal(x, digits=12):
    scale = 10**digits
    z = x*scale // 1
    a, b = divmod(abs(z), scale)
    return ("-" if z < 0 else "") + f"{a}.{b:0{digits}d}"


def certificate(row, n):
    label = row[0]
    K, theta, u, target = map(F, row[1:])
    check(0 < u < K-1 and 1 <= theta < 2, "parameters")
    e = F(1, 10**8*n*n)
    if label == "square":
        m = n
        k = 2*(m*target/2).__ceil__()-1  # nearest odd, tie at even -> smaller
        check(0 < k < m and k % 2 == 1 and -1 <= k-m*target < 1, "rounding")
        j = (-pow(k, -1, m)) % m
        ell = (k*j+1)//m
        c = (1+u)**2 if u <= 1 else 4*u
        # min of 1/x+2u+u²x on (0,1], by derivative
        check(c <= (1+u)**2 and (u <= 1 or c == 4*u), "continuous width")
    else:
        m = 2 if label == "three" else 3
        k, j, ell = 1, 0, 1
        check(F(k, m) == target, "thin lock")
        c = min((1+u*F(i, m))**2*m/i for i in range(1, m+1))
        check(c == (1+u)**2, "discrete contact")

    det = m*ell-k*j
    check(det in (1, m) and 0 <= j <= n and 0 < ell < n, "triangle")
    t = F(k, m)
    A, B = 2*e*e/(1+2*e), 2*e*e*c/(1+2*e*(1+u))
    h = (1-t)*A+t*B

    def truth(i):
        x = F(i, m)
        high = e*(1+u*x)
        return high, high-A*(1-x), high-B*x

    def old(i, y):
        x = F(i, m)
        return truth(i)[0]-A*(1-x)-B*x+(m*y-i*j)*h/det

    # All four functions are affine on the rectangle. Verify their corner ranges.
    bounds = [v for i in (0, m) for v in (*truth(i), old(i, 0), old(i, n))]
    low, high = min(bounds), max(bounds)
    check(low > 0 and high/low <= K, "joint box")
    check(1/truth(0)[1]-1/truth(0)[0] == 2, "exact radius")
    check(old(0, 0) == truth(0)[1] and old(m, j) == truth(m)[2]
          and old(k, ell) == truth(k)[0], "three locks")

    if n == 16:
        for i in range(m+1):
            z = truth(i)
            depths = [1/v for v in z]
            a = (max(depths)+min(depths))/2
            check(all(low <= v <= high for v in z) and 1/high <= a <= 1/low, "point box")
            for y in range(n+1):
                q0 = old(i, y)
                check(low <= q0 <= high, "point old")
                check(all(abs(a-v) <= 1 and (a-v)**2 <= (1/q0-v)**2+theta**2
                          for v in depths), "point protection")

    left, right, center = truth(0)[1], truth(m)[2], truth(k)[0]
    check(1/left > theta and 1/right > theta, "lock polarity")
    p = 1/(1/center+theta)
    g = p-(1-t)/(1/left-theta)-t/(1/right-theta)
    slope = g*m/det
    last = p+(n-ell)*slope
    # If last <= 0 or g <= 0, only retain the universal R/r >= 1.
    gap = max(F(1), 1/center-1/last) if g > 0 else F(1)
    return dict(shape=label, cap=row[1], theta=row[2], u=row[3], m=m, n=n, k=k,
                j=j, ell=ell, det=det, direct=n == 16, margin_floor=floor_decimal(K-high/low),
                g_over_e2_floor=floor_decimal(g/e**2), R_floor=floor_decimal(gap),
                R_over_area_floor=floor_decimal(gap/(m*n)), separated=gap > 1)


def main():
    data = [certificate(row, 2**p) for row in CASES for p in (10, 14, 18)]
    replay = [certificate(CASES[i], 16) for i in (1, 3, 4)]
    print(json.dumps({"cases": data, "direct": replay}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
