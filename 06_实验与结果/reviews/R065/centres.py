"""Check both the formal coefficient and an explicit finite negative determinant."""
from fractions import Fraction as Q
from itertools import permutations
from math import factorial, comb
import json
from exact import HERE, ETA, require, read, values, down, up


def det(a):
    n = len(a)
    result = 0
    for p in permutations(range(n)):
        t = 1
        for i,j in enumerate(p):
            t *= a[i][j]*(-1)**sum(k > j for k in p[:i])
        result += t
    return result


def scaled(n):
    # n![x^n] exp(2x-9x^2/2), no Hermite recurrence.
    return sum(factorial(n)*(-9)**k * 2**(n-2*k) // (2**k*factorial(k)*factorial(n-2*k))
               for k in range(n//2+1))


def main():
    cases = read(HERE.parent/"R058"/"distance.json")
    roster = {}
    require(set(cases)=={f"{m}/{v}" for m in [4,8] for v in ["model","joint"]})
    for key,item in cases.items():
        ids = item["active"]
        x = [Q(2*j+1,4) for j in ids]
        require(0 <= min(ids) and max(ids) <= 2*int(key[0]))
        centers = [-a for a in reversed(x)]+x
        gap = min(b-a for a,b in zip(centers,centers[1:]))
        gap2 = min(c-a for a,c in zip(centers,centers[2:]))
        require(gap == Q(1,2) and gap2 >= 1)
        roster[key] = [len(x),str(gap),str(gap2)]
    scaledH = det([[scaled(2*i+2*j+1) for i in range(5)] for j in range(5)])
    require(scaledH == -7365808021829003827245260734464)
    out = {}
    for t in [Q(1,10),Q(1,2)]:
        a = [[values((i-j)*t)[1]-values((i+j)*t)[1] for i in range(1,6)]
             for j in range(1,6)]
        D = det(a)
        require((D < -ETA) if t < Q(1,2) else (D > ETA), t, up(D, 51))
        out[str(t)] = [down(D-ETA,48),up(D+ETA,48)]
    return {"active_count_gap_gap2":roster,"formal_det":scaledH,"finite_det":out}


if __name__ == "__main__":
    print(json.dumps(main(),indent=2))
