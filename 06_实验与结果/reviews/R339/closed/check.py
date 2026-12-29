"""R339 合成分数检查。仅标准库，无参数、外部输入或文件写入。"""

from fractions import Fraction as F


def dot(x, y):
    return sum((a*b for a, b in zip(x, y, strict=True)), F(0))


def mv(A, x):
    return tuple(dot(row, x) for row in A)


def add(A, B, k):
    return tuple(tuple(a+k*b for a, b in zip(x, y, strict=True))
                 for x, y in zip(A, B, strict=True))


def outer(x):
    return tuple(tuple(a*b for a in x) for b in x)


def solve(A, y):
    # 调用点均为正定阵或正对角上三角内参，无需交换主元。
    M = [[F(v) for v in row] + [F(b)] for row, b in zip(A, y, strict=True)]
    for j in range(len(M)):
        assert M[j][j] > 0
        M[j] = [a/M[j][j] for a in M[j]]
        for i in range(len(M)):
            if i != j:
                M[i] = [a-M[i][j]*b for a, b in zip(M[i], M[j], strict=True)]
    return tuple(row[-1] for row in M)


I = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
T = ((1, 0, 1), (0, 1, 0), (1, 0, 1))
A = (0, 0, 1)
B = (1, 0, 2)
L = F(3, 10)


def screen(X, C, p=(0, 0), lam=0, K=I):
    Z = F(X[2])
    u = tuple(a/Z for a in mv(K, X)[:2])
    J = tuple((r[0]/Z, r[1]/Z, (r[2]-c)/Z)
              for r, c in zip(K[:2], u, strict=True))
    d = tuple(x-y for x, y in zip(p, u, strict=True))
    S = tuple(tuple(dot(j, mv(C, k)) + lam*(r == c)
                    for c, k in enumerate(J)) for r, j in enumerate(J))
    g = mv(J, C[2])
    b = solve(S, g)
    m, v = Z+dot(b, d), C[2][2]-dot(b, g)
    return (m, v, 1/Z-dot(b, d)/Z**2, v/Z**4), b, S, dot(d, solve(S, d))


def loss(x, y, index):
    return (x[index+1]+y[index+1])/2+(x[index]-y[index])**2/4


def check_plane():
    u, v = [screen(X, T)[0] for X in (A, B)]
    assert u == (1, 0, 1, 0) and v == (0, 0, 1, 0)
    assert loss(u, v, 0) == F(1, 4) and loss(u, v, 2) == 0
    c = screen((F(1, 2), 0, F(3, 2)), T)[0]
    assert c == (F(3, 4), 0, 1, 0) and loss(u, c, 0) == F(1, 64)
    u, v = [screen(X, T, lam=L)[0] for X in (A, B)]
    assert u == (1, F(3, 13), 1, F(3, 13))
    assert v == (F(48, 29), F(24, 29), F(17, 29), F(3, 58))
    assert loss(u, v, 0) == F(27835, 43732)
    assert loss(u, v, 2) == F(8049, 43732)
    for a in (F(1), F(1, 11), F(1, 10**7)):
        for X in (A, B):
            C = add(T, outer(X), a)
            (_, _, q, r), _, _, _ = screen(X, C)
            assert q == 1 and r == a/X[2]**2
            assert dot(A, solve(C, X))/dot(A, solve(C, A)) == (
                1 if X == A else 1/(1+a))
        assert screen(B, add(T, I, a))[0][2] == (1+2*a)/(1+5*a)
        small = add(add(T, T, a-1), I, a*a)
        assert screen(B, small, lam=a)[1][0] == 4*(1-a)/(17+5*a)
        assert screen(B, add(I, I, a-1))[0][2] == F(2, 5)


def check_rays():
    cases = 0
    signs = set()
    # 第二台针孔含斜切、不等焦距和主点。直接由 K 解归一射线。
    for K in (I, ((4, 1, -2), (0, 3, 1), (0, 0, 1))):
        for X in (A, B, (-1, 2, 3)):
            for C in (I, ((2, 1, -1), (1, 4, 2), (-1, 2, 5))):
                for p in ((0, 0), (1, 0), (-2, 3), (4, -5), (-1, -1)):
                    h = solve(K, (*p, 1))
                    (m, v, q, r), b, S, e = screen(X, C, p, K=K)
                    (ml, vl, _, _), bl, _, _ = screen(X, C, p, L, K)
                    assert vl-v == L*dot(bl, b)
                    assert b == tuple(z+L*u for z, u in zip(bl, solve(S, bl)))
                    Qx, Qh = solve(C, X), solve(C, h)
                    chi = dot(X, Qx)
                    assert q == dot(h, Qx)/chi
                    assert r == 1/(X[2]**2 * chi) and r > 0
                    assert q/(q*q + r*e) == dot(h, Qx)/dot(h, Qh)
                    assert X[2]**2*r/(q*q + r*e) == 1/dot(h, Qh)
                    signs.add((q > 0)-(q < 0))
                    cases += 1
    assert signs == {-1, 0, 1}
    return cases


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需开启断言")
    check_plane()
    print("Plane checks passed. Exact ray identities passed for", check_rays(), "cases.")
