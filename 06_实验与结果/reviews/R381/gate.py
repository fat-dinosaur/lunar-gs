"""R381。固定双眼足迹下共同过半排序的精确反证。"""

from fractions import Fraction as F
from itertools import permutations, product
from math import prod

HALF = F(1, 2)


def feasible(views, order):
    for eye in views:
        trans = [1] * len(eye[0])
        for i in order:
            mass = sum(eye[i])
            gain = sum(x*t for x, t in zip(eye[i], trans, strict=True))
            if mass <= 0 or 2*gain < mass:
                return False
            trans = [t*(1-x) for x, t in zip(eye[i], trans, strict=True)]
    return True


def peel(views):
    left = list(range(len(views[0])))
    last = []
    while left:
        for i in left:
            ok = True
            for eye in views:
                isolated = sum(eye[i])
                final = sum(a*prod(1-eye[j][p] for j in left if j != i)
                            for p, a in enumerate(eye[i]))
                if isolated <= 0 or final < HALF*isolated:
                    ok = False
                    break
            if ok:
                last.append(i)
                left.remove(i)
                break
        else:
            return None
    return tuple(reversed(last))


def possible(views):
    return any(feasible(views, p) for p in permutations(range(len(views[0]))))


def single(values):
    return tuple((x,) for x in values)


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    for n, alpha, expected in ((2, F(3, 5), False), (3, F(3, 10), False), (4, F(1, 10), True)):
        eye = single([alpha]*n)
        assert 1-(1-alpha)**n >= HALF*n*alpha
        assert possible([eye, eye]) == expected
    opposite = single([F(3, 5), F(1, 10)])
    assert possible([opposite]) and possible([opposite[::-1]])
    assert not possible([opposite, opposite[::-1]])
    choices = [F(1, 10), F(3, 10), HALF, F(3, 5)]
    n = yes = separate = 0
    for seq in product(choices, repeat=6):
        n += 1
        views = [single(seq[:3]), single(seq[3:])]
        order = peel(views)
        brute = possible(views)
        assert brute == (order is not None)
        if brute:
            assert feasible(views, order)
            yes += 1
        if all(possible([v]) for v in views):
            separate += 1
    assert n == 4096
    print("all, jointly possible, independently possible, missed by independent tests:",
          n, yes, separate, separate-yes)
    # 复核者给出的滤波后 3×3 反例；不据此调整上面的枚举。
    a = tuple(F(4, 5) * F(1, 4)**(i*i+j*j)
              for i, j in product((-1, 0, 1), repeat=2))
    shares = [sum(x*(1-x)**k for x in a)/sum(a) for k in range(3)]
    assert shares == [1, F(11, 20), F(161, 400)]
    assert possible([[a]*2]*2) and not possible([[a]*3]*2)
    print("three overlapping, fractions:", [str(v) for v in shares])


if __name__ == "__main__":
    main()
