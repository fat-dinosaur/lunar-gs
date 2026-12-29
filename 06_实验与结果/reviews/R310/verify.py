"""R310 独立复核。用原地址重心坐标算三处末行读数，用二次式查全列真宽。"""

import json
from fractions import Fraction as F
from pathlib import Path


BASE = Path(__file__).resolve().parent.parent / "R299"


def down(x):
    """有理数向负无穷取 12 位，不转浮点。"""
    assert type(x) in (int, F)
    z = x * 10**12 // 1
    a, b = divmod(abs(z), 10**12)
    return ("-" if z < 0 else "") + f"{a}.{b:012d}"


def width(m, pair1, pair2):
    # 高逆深 H 与较低逆深 L。检查 2HL-H+L 在 i=0..m 的全局最小值。
    h, l = pair1[0], pair2[0]
    a, b = (pair1[1]-h)/m, (pair2[1]-l)/m
    assert all(x >= y > 0 for x, y in zip(pair1, pair2))
    A, B, C = 2*a*b, 2*(h*b+l*a)-a+b, 2*h*l-h+l
    candidates = [0, m]
    if A > 0:
        z = -B // (2*A)
        candidates += [i for i in (z, z+1) if 0 < i < m]
    assert min((A*i+B)*i+C for i in candidates) >= 0


def certificate(m, n, j, k, ell, K, u, theta, e, continuous):
    det = m*ell-k*j
    assert 0 < k < m <= n and 0 <= j <= n and 0 < ell < n and det > 0
    assert 1 <= theta < 2 and 0 < u < K-1 and e > 0
    t = F(k, m)
    if continuous:
        c = (1+u)**2 if u <= 1 else 4*u
        contact = None
    else:
        c, contact = min(((m+u*i)**2/(m*i), i) for i in range(1, m+1))
    # 逆深平面由两端读数指定，真面沿行方向不变。
    H = e, e*(1+u)
    L = e/(1+2*e), H[1]
    V = H[0], H[1]-2*e**2*c/(1+2*H[1])
    width(m, H, L)
    width(m, H, V)
    assert 1/L[0] - 1/H[0] == 2
    lock = L[0], V[1], e*(1+t*u)
    sites = ((0, 0), (m, j), (k, ell))

    def weights(i, y):
        w1, w2 = F(ell*i-k*y, det), F(m*y-j*i, det)
        assert w1*m+w2*k == i and w1*j+w2*ell == y
        return 1-w1-w2, w1, w2

    def dot(x, y):
        return sum(a*b for a, b in zip(x, y, strict=True))

    def old(i, y):
        return dot(weights(i, y), lock)

    assert tuple(old(*point) for point in sites) == lock
    box = [*H, *L, *V, *(old(i, y) for i in (0, m) for y in (0, n))]
    lo, hi = min(box), max(box)
    assert lo > 0 and hi <= K*lo
    if n == 16:
        for i in range(m+1):
            z = [1/((1-F(i, m))*a+F(i, m)*b) for a, b in (H, L, V)]
            mid = (max(z)+min(z))/2
            for y in range(n+1):
                base = 1/old(i, y)
                assert 1/hi <= base <= 1/lo and 1/hi <= mid <= 1/lo
                assert all(abs(mid-x) <= 1 and (mid-x)**2 <= (base-x)**2+theta**2 for x in z)

    # 三处恰好正确的世界分别给逆深上限、上限、下限。
    assert theta*max(lock) < 1
    ends = tuple(a/(1-sign*theta*a) for a, sign in zip(lock, (1, 1, -1)))
    g = ends[2]-(1-t)*ends[0]-t*ends[1]

    def last(i, true_q):
        w = weights(i, n)
        assert w[0] <= 0 and w[1] <= 0 and w[2] >= 0
        bound = dot(w, ends)
        assert bound > 0
        return 1/true_q-1/bound

    left, right, center = [last(i, q) for i, q in zip((0, m, k), lock)]
    # 用不同的端列公式再验符号与大小。
    for col, length, y in ((0, n, left), (1, n-j, right)):
        a = F(length*m, det)
        U = ends[col]
        assert y == theta + a*g/(U*(U+a*g))
    original = max(F(1), center) if g > 0 else F(1)
    return dict(m=m, n=n, k=k, det=det, g=g/e**2, base=original, margin=K-hi/lo,
                left=left, right=right, contact=contact, G=2*(1-t+t*c)-theta*(2+4*u*t+u*u*t*(1+t)))


def short(r):
    return dict(m=r["m"], n=r["n"], k=r["k"], det=r["det"], center_rule=down(r["base"]),
                left=down(r["left"]), right=down(r["right"]), sign_g=(r["g"]>0)-(r["g"]<0))


def archived():
    rows = json.loads((BASE/"checks.json").read_text(encoding="utf-8"))
    results = []
    for a in rows["cases"]+rows["direct"]:
        m, n = a["m"], a["n"]
        r = certificate(m, n, a["j"], a["k"], a["ell"], F(a["cap"]), F(a["u"]), F(a["theta"]),
                        F(1, 10**8*n*n), a["shape"] == "square")
        assert r["det"] == a["det"] and a["direct"] == (n == 16)
        assert down(r["margin"]) == a["margin_floor"] and down(r["g"]) == a["g_over_e2_floor"]
        assert down(r["base"]) == a["R_floor"] and down(r["base"]/(m*n)) == a["R_over_area_floor"]
        assert (r["base"] > 1) == a["separated"]
        assert max(r["left"], r["right"]) > 1
        results.append(dict(cap=a["cap"], theta=a["theta"], **short(r)))
    assert len(results) == 24 and sum(r["center_rule"] == down(1) for r in results) == 4
    return results


def dense():
    theta = F("1.071796769724491")
    assert 0 < 8-theta and (8-theta)**2 < 48
    result = []
    for a in json.loads((BASE/"dense.json").read_text(encoding="utf-8")):
        m, n = a["m"], a["n"]
        assert n == m**4
        r = certificate(m, n, a["j"], a["k"], a["ell"], F("2.4"), F("1.3660254")-F(1, 5*m),
                        theta, F(1, 10**8*m*m*n), False)
        assert r["det"] == 1 and r["contact"] == a["contact"] == a["contact_expected"] == m-a["k"]
        assert down(r["g"]*m*m) == a["m2_g_e2_floor"] and down(r["G"]*m*m) == a["m2_G_floor"]
        assert down(r["base"]) == a["R_floor"] and down(r["base"]*m/n) == a["R_m_n_floor"]
        assert r["base"] > 1 and a["separated"]
        result.append(dict(contact=r["contact"], **short(r)))
    assert len(result) == 3
    return result


def interior():
    # K=9/4 时连续最优 v=(sqrt(117)-5)/16，J_c=2/(2-v^2)。
    # 以正数平方验证所用预算略高，故同一证书也适用于真临界。
    m, theta = 103, F("1.070757")
    assert 142 - 256*(2-2/theta) > 0
    assert (142 - 256*(2-2/theta))**2 < 100*117
    r = certificate(m, m**3, 24, 30, 7, F(9, 4), F(5, 4)-F(1, m**3), theta,
                    F(1, 10**8*m**6), False)
    assert r["contact"] == 82 and r["base"] > 900 and r["det"] == 1
    return dict(cap="9/4", theta=str(theta), contact=r["contact"], **short(r))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请启用断言")
    print(json.dumps(dict(original=archived(), dense=dense(), interior=interior()), indent=2, sort_keys=True))
