"""人工直线迹。整数比较所有网格样点，Fraction 在登记的跨度上独立核验。"""
import sys
from fractions import Fraction as F

D = 1000
REPORT = {100, 250, 500, 750, 1000, 1100, 1200, 1224, 1225,
          1300, 1350, 1380, 1390, 1400, 1414}


def width_witness(n, t, m, ratio):
    abc = []
    slope = min(2 * (1 + t * F(i, n))**2 * F(n, i) for i in range(1, n+1))
    for k in range(n + 1):
        x = F(k, n)
        values = (0, 2, slope * x)
        w = (1 + t * x)**2
        assert max(values) - min(values) <= 2 * w
        abc.append((min(values), max(values), w))
    a = F(m, n)
    left = (1 - a) * abc[0][1] + a * abc[n][1] - abc[m][0]
    denom = (1 - a) * abc[0][2] + a * abc[n][2] + abc[m][2]
    assert left / denom - 1 == ratio


def main():
    rows = []
    peaks = []
    more = mismatch = replay = checks = 0
    for j in range(1, 1415):
        t = F(j, D)
        best, winner = (0, 1), None
        for n in range(2, 49):
            # k 与 k+1 的目标差在 k(k+1)t²=n² 处换号。平手取较小 k。
            first = 1
            while first < n and j*j*first*(first + 1) < D*D*n*n:
                first += 1
            if j in REPORT:
                terms = [0] + [F(n, h) + t*t*F(h, n) for h in range(1, n + 1)]
            for m in range(1, n):
                k = max(first, m)
                num = 2*m*n*(n-k)*D*D + m*k*j*j*(2*k-n-m)
                den = k*(2*n*n*D*D + 4*m*n*D*j + m*(n+m)*j*j)
                if n == 2:
                    three = num, den
                if num*best[1] > den*best[0]:
                    best, winner = (num, den), (m, n, k)
                if j in REPORT:
                    a = F(m, n)
                    brute = 2*(1 - a + a*(min(terms[m:]) + 2*t))
                    assert F(num, den) + 1 == brute / (2+4*a*t+(1+a)*a*t*t)
                    checks += 1
        excess = F(*best)
        more += excess > F(*three)
        if not peaks or excess > peaks[-1][0]:
            peaks.append((excess, j, winner))
        high, j0, (m0, n0, k0) = peaks[-1]
        if j > D:
            mismatch += (m0, n0) not in {(1, 3), (1, 2)}
        if j in REPORT:
            m, n, k = winner
            if j <= D:
                mismatch += F(m, n) != 1 / (2 + t)
            width_witness(n, t, m, excess)
            if k == n:
                replay += 1
            rows.append(f"| {j} | {m}/{n} | {k} | {excess} | {j0} | {m0}/{n0} | {high} |")
    change = [(j, m, n) for j, (_, _, (m, n, _)) in enumerate(peaks)
              if j and peaks[j][1] > D and peaks[j-1][2][:2] != (m, n)]
    print(f"直接复核 {checks}，胜三列 {more}，预判失配 {mismatch}，末端见证 {replay}。")
    print("千分步号超过 1000 后历史最大形状的改变",
          [(peaks[i][1], m, n) for i, m, n in change])
    print()
    print("| 步号 | m/n | k | 当前超额 | 保持纪录的步号 | m/n | 纪录超额 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    print(*rows, sep="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
