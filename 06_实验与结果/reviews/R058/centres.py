"""Exact sign tests for the corrected scope of the half-line kernel argument."""
import json
from pathlib import Path


def minor(n):
    # 3^j He_j(2/3), with probabilists' Hermite polynomials.
    a = [1, 2]
    for j in range(1, 4*n):
        a.append(2*a[j]-9*j*a[j-1])
    M = [[a[2*(i+j)+1] for j in range(n)] for i in range(n)]
    last = 1
    for k in range(n-1):
        if M[k][k] == 0:
            raise ArithmeticError("zero leading minor")
        for i in range(k+1,n):
            for j in range(k+1,n):
                M[i][j], rem = divmod(M[i][j]*M[k][k]-M[i][k]*M[k][j], last)
                if rem:
                    raise ArithmeticError("inexact Bareiss division")
        last = M[k][k]
    return M[-1][-1]


def main():
    path = Path(__file__).resolve().parent
    cases = json.loads((path/"distance.json").read_text(encoding="utf8"))
    expected = {f"{m}/{goal}" for m in (4,8) for goal in ("model","joint")}
    if set(cases) != expected:
        raise ArithmeticError("case roster")
    for label, case in cases.items():
        m = int(label.split("/")[0])
        active = case["active"]
        if not (active == sorted(set(active)) and 0 <= min(active) <= max(active) <= 2*m):
            raise ArithmeticError("outside the half-grid")
        x4 = [2*j+1 for j in active]
        full4 = [-z for z in reversed(x4)]+x4
        spacing4 = min(b-a for a, b in zip(full4,full4[1:]))
        if spacing4 < 2:
            raise ArithmeticError("triple overlap possible")
        print(label, "columns", len(x4), "minimum spacing times four", spacing4)
    det = [minor(n) for n in range(1, 6)]
    if min(det[:4]) <= 0 or det[-1] >= 0:
        raise ArithmeticError("unexpected leading signs")
    print("scaled Hermite determinants", det)


if __name__ == "__main__":
    main()
