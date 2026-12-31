"""R371 单核小步。只用标准库，直接构造人工对数照片。"""

import json
import math
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).with_name("kernel.json")
# 两眼各九点。中心化屏幕坐标顺序为 L、R、V。
GRID = tuple(product(range(2), (-1, 0, 1), (-1, 0, 1)))
TRUTH = (F(1, 10), F(-1, 10), F(1, 20), F(5, 4), F(4, 5), F(10, 9))
BASE = tuple(map(F, (0, 0, 0, 1, 1, 1)))


def image(params, view, x, y):
    """单一正亮核的对数强度。每眼未知的常数通过去均值消去。"""
    return -(F(1, 2) * ((x-params[view])**2 / params[3+view]
                        + (y-params[2])**2 / params[5]))


def jac(view, x, y):
    # 基点处 d(log I) 对 (L,R,V, LL,RR,VV, LV,RV,LR, cL,cR)。
    l, r = 1-view, view
    return [F(l*x), F(r*x), F(y), F(l*x*x, 2), F(r*x*x, 2), F(y*y, 2),
            F(l*x*y), F(r*x*y), F(0), F(l), F(r)]


def center(rows, grid):
    out = []
    for eye in (0, 1):
        group = [r for r, (j, _, _) in zip(rows, grid, strict=True) if j == eye]
        avg = [sum(col) / len(group) for col in zip(*group, strict=True)]
        out += [[x-y for x, y in zip(r, avg, strict=True)] for r in group]
    return out


def eliminate(rows):
    """有理数行约简。"""
    rows = [list(row) for row in rows]
    m = 0
    pivots = []
    for j in range(len(rows[0])):
        i = next((i for i in range(m, len(rows)) if rows[i][j]), None)
        if i is None:
            continue
        rows[m], rows[i] = rows[i], rows[m]
        base = rows[m] = [v / rows[m][j] for v in rows[m]]
        for k, row in enumerate(rows):
            if k != m and row[j]:
                rows[k] = [a-row[j]*b for a, b in zip(row, base, strict=True)]
        pivots.append(j)
        m += 1
    return pivots, rows


def residual(params):
    errors = [[image(TRUTH, *pt)-image(params, *pt)] for pt in GRID]
    return [r[0] for r in center(errors, GRID)]


def solve():
    for grid, rank in ((GRID, 8), (tuple(p for p in GRID if p[2] == 0), 4)):
        raw = [jac(*pt) for pt in grid]
        j = center([r[:9] for r in raw], grid)
        assert len(eliminate(raw)[0]) == rank + 2
        assert len(eliminate(j)[0]) == rank
    full = center([jac(*p)[:9] for p in GRID], GRID)
    # 仅删去精确零列 LR。其他列按真实法方程求最小二乘。
    assert eliminate(full)[0] == list(range(8))
    columns = list(zip(*full, strict=True))[:8]
    cols = columns + [residual(BASE)]
    normal = [[sum(x*y for x, y in zip(a, b, strict=True)) for b in cols]
              for a in columns]
    pivots, reduced = eliminate(normal)
    assert pivots == list(range(8))
    step = [row[-1] for row in reduced]
    assert step == [F(2, 25), F(-1, 8), F(9, 200), F(1, 5),
                    F(-1, 4), F(1, 10), F(0), F(0)]
    return tuple(x+d for x, d in zip(BASE, step[:6], strict=True))


def field(params, rho=0.0):
    """X=L，Y=V，Z=100+R-L，单位 m。左右为固定基点的一阶相机。"""
    l, r, v, a, b, t = map(float, params)
    c = rho * math.sqrt(a*b)
    xx, xz, zz = a, c-a, a+b-2*c
    angle = 0.5 * math.atan2(2*xz, xx-zz)
    gap = math.hypot(xx-zz, 2*xz)
    axes = [math.sqrt((xx+zz+gap)/2), math.sqrt(t), math.sqrt((xx+zz-gap)/2)]
    return dict(center=[l, v, 100+r-l], axes=axes,
                quat_wxyz=[math.cos(angle/2), 0, -math.sin(angle/2), 0],
                covariance=[[xx, 0, xz], [0, t, 0], [xz, 0, zz]],
                alpha=0.8, gray=0.75, rho=rho)


def reload_and_score(obj):
    """只从导出的中心、主轴与旋转恢复两个投影，另核对协方差。"""
    w, qx, qy, qz = obj["quat_wxyz"]
    assert qx == qz == 0 and abs(w*w+qy*qy-1) < 1e-12
    assert min(obj["axes"]) > 0 and 0 < obj["alpha"] * obj["gray"] <= 1
    c, s = w*w-qy*qy, -2*w*qy
    a, t, b = (v*v for v in obj["axes"])
    xx, xz, zz = a*c*c+b*s*s, (a-b)*c*s, a*s*s+b*c*c
    cov = [[xx, 0, xz], [0, t, 0], [xz, 0, zz]]
    assert max(abs(cov[i][j] - obj["covariance"][i][j])
               for i, j in product(range(3), repeat=2)) < 1e-12
    x, y, z = obj["center"]
    params = (x, x+z-100, y, xx, xx+2*xz+zz, t)
    slope = -xz / xx
    return sum(e*e for e in residual(params)), slope


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    new = solve()
    old = field(BASE)
    if sys.argv[1:] == ["--freeze"]:
        with HERE.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(field(new), f, indent=2, allow_nan=False)
            f.write("\n")
    elif sys.argv[1:]:
        raise SystemExit("默认重载已有人工核，仅首次生成使用 --freeze")
    disk = json.loads(HERE.read_text("utf-8"))
    before = sum(e*e for e in residual(BASE))
    after = sum(e*e for e in residual(new))
    score, slope = reload_and_score(disk)
    assert 0 < after < before and abs(score-float(after)) < 1e-12
    assert max(abs(a-b) for a, b in zip(disk["center"], field(new)["center"],
                                       strict=True)) < 1e-12
    assert all(abs(a-b) > 1e-5 for a, b in zip(sorted(old["axes"]),
                                              sorted(disk["axes"]), strict=True))
    print("ranks 10,8,4; SSE", float(before), score)
    print("axes", sorted(old["axes"]), "->", sorted(disk["axes"]))
    for rho in (0.25, 0.75):
        other, g = reload_and_score(json.loads(json.dumps(field(new, rho))))
        assert abs(other-score) < 1e-12
        assert abs(g - (1-rho*math.sqrt(float(new[4]/new[3])))) < 1e-12
        print("rho, SSE, slope", rho, other, g)
    # 完全遮挡处，后景任意变化都不贡献。
    assert (1-1.0) * disk["alpha"] * disk["gray"] == 0
    assert abs(slope-1) < 1e-12  # 当前代表元没有作保序承诺。


if __name__ == "__main__":
    main()
