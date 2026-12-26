"""Independent costs and direct comparison with the author's published bounds."""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import json
from distance import S, basis, need, V
from fixed import PI

HERE = Path(__file__).resolve().parent
M = F(1, 10**20)


def series(x, fun):
    # |x| < 6, 128 terms. Error below 10^-45, including pi rounding.
    need(abs(x) < 6)
    if fun == 'exp':
        return sum(x**j / factorial(j) for j in range(128))
    parity = int(fun == 'sin')
    return sum((-1)**(j//2)*x**j/factorial(j) for j in range(parity, 128, 2))


def h(x):
    return series(x/2, 'sin') / (x/2) * series(-9*x*x/32, 'exp')


def compare():
    rows = json.loads((HERE/"horizontal.json").read_text(encoding="utf8"))
    path = HERE.parents[2]/"01_基础知识"/"psf_plane"/"verified.txt"
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("center "):
            head, m, s, _, n, lo, up, _, _, noise = line.split()
            key = m + "/" + s
            need(key not in seen)
            seen.add(key)
            need(rows[key] == {"value": [lo, up], "noise_upper": noise, "changes": int(n)})
    need(len(seen) == len(rows) == 14)
    print("horizontal records agree", len(seen))
    q, a = F(229, 100), F(445, 100000)
    pi = F(round(10**50*PI), 10**50)
    sq = sum((-1)**(i%2)*(basis(i*S+S//2, S)[2]-basis(i*S-S//2, S)[2])
             for i in range(-12, 13))
    zero = a/(h(q)*F(sq, S))
    row = a*(series(q/4, "cos")/h(q)+series(q/4, "sin")/h(2*pi-q))
    measured = 2*a*series(q, "sin")
    need(zero+M < F(".484243064") and row+M < F(".489073689"))
    need(measured-M > F(".0066957421"))
    print("zero, single, observed", float(zero), float(row), float(measured))
    for m, delta, limit in [(4, ".00001", ".0065138884"), (8, ".00004", ".0061925816")]:
        data = rows[f"{m}/1"]
        cutoff = F(V, S)*F(data["value"][1])
        gap = measured-cutoff-2*F(delta)*(1+F(data["noise_upper"]))
        need(cutoff+M < F(limit) and gap > M)
        print("width, cutoff, robust margin", 2*m+1, float(cutoff), float(gap))


if __name__ == "__main__":
    compare()
