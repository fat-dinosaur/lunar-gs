"""R111 TAIL.md, section 4. Integer and rational arithmetic; no samples."""
from fractions import Fraction as Q
from math import ceil


def enclosure(rank, ell, B, negative):
    unit = 10**9
    upper = []
    for i in range(129):
        s2 = Q(i,32)**2
        x = s2*ell**2/(rank + 4*s2*B + (4*(ell+B) if negative else 0))
        term = total = Q(1)
        for j in range(1,13):
            term = term*x/j
            total += term
        upper.append(Q(ceil(unit*(1+s2/2)/(1+s2)/total),unit))
    # total is now the exponential lower bound evaluated at L=4.
    q = Q(ceil(unit/total),unit)
    if q > Q(1,2):
        raise ArithmeticError("tail condition")
    return (sum(upper[:-1])/32+4*q)/3


if __name__ == "__main__":
    for case in [(360,25,7,True),(556,28,4,False)]:
        c = enclosure(*case)
        if c >= Q(1,4):
            raise ArithmeticError("insufficient bound")
        print(case, c, float(c))
