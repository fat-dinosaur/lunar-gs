# R272　两个代数检查

只查[归约第 4 节](REDUCTIONS.md)和 [R263 §4.2](../R263/PHASE.md) 的数值代入。使用 Python 3.12 标准库，单线程，有理数比较，浮点只用来显示。未运行原核查程序，未读数据。下列数来自本轮运行。

1. 枚举 $1\le w\le z\le y\le x\le12$，$x+w=y+z$ 的 203 个整数四元组和 $0,1/12,\ldots,2$ 共 25 档预算比。把 R252 的单关系权取为四个平方。5,075 组均未超过第 4 节的切空间上界，其中另指定 1,158 组必须取等，均取等。后一个数只计指定的核验，不是所有等号情形的计数。
2. 以 $L$ 为第一列，$t=L^{-3}$。核 R263 的近点跨度、$F$ 位于目标真值和初始逆深度之间、目标误差大于 2。后两列分别是 $F/t$ 和 $(1/t-1/F)/L^3$。预期极限 $28/27$、$1/28$。后者换到 $\kappa^{3/2}$ 作分母还要乘 $(1-1/L)^{3/2}$，故两种归一化只在极限下一致。

| $L$ | $F/t$ | $1-t/F$ |
|---:|---:|---:|
| 100 | 1.028651699 | 0.027853645 |
| 1,000 | 1.036198096 | 0.034933567 |
| 10,000 | 1.036953138 | 0.035636266 |
| 1,000,000 | 1.037036198 | 0.035713506 |

这两项都不是对任意真值集的穷举，也没有独立求解非线性受限中心，不能替代全局证明。

```python
from fractions import Fraction as Q

n, eq = 0, 0
for x in range(1, 13):
    for y in range(1, x+1):
        for z in range(1, y+1):
            w = y+z-x
            if w < 1:
                continue
            L, s = x*x, w*w
            W = L+y*y+z*z+s
            k2 = Q(L, s)
            for j in range(25):
                u = Q(j, 12)
                if u <= 1:
                    val = max(1, min(1+(W-(1+u)*L)/s, Q(W,s)-1))
                    limit = min(1+2*k2, 3+(1-u)*k2)
                    sharp = (x == y)
                else:
                    val = max(1, Q(2*(W-L), W), (2*(W-L)-u*(W-s))/s)
                    limit = max(Q(3,2), 6-3*u)
                    sharp = (x == w)
                assert val <= limit
                if sharp:
                    assert val == limit
                    eq += 1
                n += 1
print(n, eq)

for a in (100, 1000, 10000, 1000000):
    x, y, t = a-1, 2*a-1, Q(1, a**3)
    u = Q(4,3)
    db, dc = Q(2,x*(x+2)), Q(8,y*(y+2))
    q = (Q(1,x)+Q(4,y)+4*t)/9
    f = (9/(1/q+u)-1/(x+2-u)-4/(y+2-u))/4
    assert x < 1/q < 1/(q-max(db,dc)/9) < 1/q+2 < 1/t
    assert t < f < t+(db+dc)/4 <= Q(1,x)
    assert 1/t-1/f > 2
    print(a, f"{float(f/t):.9f}", f"{float(1-t/f):.9f}")
```
