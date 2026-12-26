# E018 · 仅凭两段短窗，位移能向哪边走？

给定同一条静态连续辐射 $0\le f\le1$，观测前用标准差 0.75 格的归一高斯和宽 1 格的归一盒积分，记 $A=K*f$。给两帧 $y_i=A(i)+e_i$ 和 **$z_i=A(i+d)+e_i'$**，每样本误差绝对值至多 $\epsilon$，$d\in[-0.5,0.5]$ 格。这里用加号。无带限、无周期、无窗外填补，也无纹理形态先验。

**能做的是排除不可能的位移。** 对任意权重，把想知道的投影核用首帧观测核的线性组合近似。剩下的核在整条实轴取绝对积分，乘以 1/2 就覆盖了未知辐射相对中灰的最坏影响。若连这份余量和全部噪声都无法解释第二帧，才排除相应位移。核内跨像元的正负抵消可直接缩短外包。空间积分和时间格间余项都要验证。

[运行前预言](predictions.md) · [数学证明与舍入审计](proof.md) · [反例、分组结果与局限](evidence.md) · [可复算记录](results.json)

## 接入与一个精确算例

将本目录的**父目录**加入模块搜索路径，或在 `02_高斯泼溅学习` 下执行。函数只需标准库和 NumPy。输入为同长的一维数组或序列，按连续节点从左到右排列。主用长度 9、17，支持 1 至 17。无需提供真值、样本以外的测量或图像文件。

```python
from fractions import Fraction as F
from psf_motion_cone import interval, limit_step, slope, integrated, project

eps = F(1, 1000)
y = [F(1, 2) + F([0, 1, 0, -1][i % 4], 5) + eps*(-1)**i for i in range(9)]
z = [F(1, 2) + F([3, 4, -3, -4][i % 4], 25) - eps*(-1)**i for i in range(9)]
b = [0] + [(a-c)/2 for a, c in zip(y[2:], y[:-2])] + [0]

bounds = interval(y, z, eps)
print(bounds)
print(tuple(map(float, slope(y, eps, b))))
print(integrated(y, z, eps, b), project(y, z, eps, b))
proposal = sum(bi*(zi-yi) for bi, yi, zi in zip(b, y, z)) / sum(v*v for v in b)
print(float(proposal), limit_step(proposal, bounds))
```

这是有物理解的有理数输入。取 $A(x)=1/2+\sin(\pi x/2)/5$，相移 $\theta=\arctan(3/4)$，于是 $\cos\theta=4/5,\ \sin\theta=3/5$，真位移为 $d=2\theta/\pi\approx0.4096655294$ 格。物方可用 $f=1/2+\sin(\pi x/2)/(5H(\pi/2))$。因 $H(\pi/2)=2\sqrt2\,e^{-9\pi^2/128}/\pi>0.4$，幅度合法。这个不等式用 $\pi<22/7$ 及 $e^{-x}\ge1-x+x^2/2-x^3/6$ 即可核对。两帧加入相反的交错误差，刚好达到预算。这里的重复数值是该函数在实轴上的解析取样，算法没有使用循环边界。

1. 中心差分 $b$ 只有第 3、5、7 个元素非零，依次为 $-1/5,1/5,-1/5$。仅凭首帧，$b^\mathsf TA'(i+t)$ 在**整个**搜索域上落入约 $[0.12812,0.21509]$ 灰度平方/格。
2. 观测投影 $b^\mathsf T(z-y)=181/2500$，误差上界 $2\epsilon\|b\|_1=3/2500$。结合导数下界，立即证明 $d>0$。分格积分给出约 $[0.35017,0.46951]$ 格。同一投影直接验证核给约 $[0.35479,0.46269]$ 格。
3. 全组方向求交返回约 **$[0.39219,0.42698]$ 格**。原提议 $181/300\approx0.60333$ 格已越过真值。保守截步到实际下端点约 $0.39219$ 格。正文小数只用于展示，程序请使用原函数返回的端点。
4. 将代码中的 `eps` 改为 `F(0)`，完全无噪声时仍得约 $[0.40676,0.41397]$ 格。非零宽度可能来自模型歧义及有限证书的松弛。

## 接口契约

| 接口 | 返回与限制 |
|---|---|
| `interval(y,z,eps)` | 双向多投影外包，浮点二元组。包含所有与输入相容的真位移。不确定、超出快路径范围或约束冲突时可退回 `(-0.5,0.5)`。包含零就不作严格方向判断 |
| `slope(y,eps,b)`、`bands(y,eps,b)` | 任意实权重，返回精确有理数界。前者返回整个搜索域的上下界，后者返回 32 个闭格的 `(t0,t1,lower,upper)`。异常输入报错 |
| `integrated(y,z,eps,b)` | 首帧导数分段积分与第二帧投影相交，使用传入权重 |
| `project(y,z,eps,b)` | 单方向直接核验证，采用归一并量化后的权重。与 `integrated` 均可独立给出外包 |
| `limit_step(proposal,bounds)` | 对已换成相同加号约定和格单位的标量提议，若 $0<l\le d\le h$，只让正提议走到 $\min(l,\mathrm{proposal})$。负区间对称处理，其他情况返回 0 |

任一真实位移都在返回的闭外包内，**不保证每个内点可实现**。同一模型下可把多个可靠外包再次求交。截步采用离零较近的端点，保证不越过任何兼容位移。若仅仅将提议投影到整个外包，仍可能越过真值。GS 和传统方法都可给提议，均需先有相同的位移定义。没有宣称截步一定降低渲染损失。

输入依传入数值解释，量化、上游浮点误差等必须纳入 $\epsilon$。快路径要求样本在 $[-0.5,1.5]$ 内，取整扩张后的误差不超过 1。超范围不裁灰度。小数读数若要求十进制精确语义，可传 `Fraction`。核和位移定义有误、跨帧增益不符、遮挡或局部位移不一致都会破坏物理保证。

## 结果与复算

[脚本](demo.py)全部 720 项合成压力测试包含真位移，640 个非零位移中 369 个严格认证方向，错误方向 0。全体中位宽度 0.21640 格，287 项返回整域。低频和混合纹理各为 80/80，混叠与歧义纹理各为 0/80。甚至存在**同一物方、同样两帧、无噪声、真位移可以互为正负**的解析例。不得将人工分布解释为实际月面覆盖率。

从本目录用 PowerShell 7 运行。`$conda` 指向本机已有 conda 可执行文件。Python 3.12.13、NumPy 1.26.4 已通过[11 项测试](test_motion.py)。命令向终端输出，不覆盖归档。

```powershell
if (-not $conda) { $conda = $env:CONDA_EXE }
if (-not $conda) { $conda = Read-Host '输入本机 conda 可执行文件路径' }
& $conda run -n py312 --no-capture-output python -B test_motion.py
if ($LASTEXITCODE -ne 0) { throw '核验失败' }
& $conda run -n py312 --no-capture-output python -B demo.py
if ($LASTEXITCODE -ne 0) { throw '复算失败' }
& $conda run -n py312 --no-capture-output python -B demo.py --time
```

[实现](__init__.py)使用浮点拟合候选，由[核验模块](_kernel.py)重新计算整数见证。归档 LF 字节 SHA-256 为 `106e3e1939dc05a19694fe37cd55d1344743eea8ab20b19d3253f1a0f29aebb3`。此处为 E018 的独立一维子问题开发，自 `ae4a200` 起工作，[预言](predictions.md)先提交于 `21f0cd2`。未接入其他小组的实现或任何真实数据。
