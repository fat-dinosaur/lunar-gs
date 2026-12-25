# E017 · 固定像面上的传感器参照

**人工开发控制。** 研究的问题是，固定的探测器像元收到的亮度如何随地面运动变化。沿用公开仓库 [E015 相机和材料](../../05_算法代码/positive_splat/camera.py) 与[全部组合](../../05_算法代码/positive_splat/grid.md)，按[事前约定](plan.md)另设像面光学模型。E015 的物方高斯作用在物方真交点周围。本参照先对每条像面射线求交，再平均其原始材料值和运动响应。两者在斜视或曲面上一般不同。仅覆盖这一合成单片，未拟合真实设备、阴影、遮挡或月面数据。

## 调用与复算

从仓库根目录启动。依赖 NumPy，使用同仓库的 `camera.py` 和 `moment.py`。查询坐标、格距按该模型取 m，亮度无量纲，导数单位为亮度每单位扰动参数，三种运动各沿用其参数化。

```python
import sys
import numpy as np
sys.path[:0] = ["04_月球数据", "05_算法代码/positive_splat"]
from camera import Camera, PHASE
from screen_truth import reference

cam, h = Camera(1, 2, 2), .5
q = cam.project(h * np.asarray(PHASE[2]))[0]
value, derivative = reference(cam, q, h, area=True, t=0.)
```

`area=False` 保留光学模糊，仅去掉像元面积。`t` 改变表面，调用方需保持 `q` 不动。仅用于原定义的相机、材料、$0<h\le0.5$ 和中心附近的小扰动。无法证明局部覆盖或求交失败则抛出 `ArithmeticError`，调用方应记录失败。拒绝本身不能证明实际不可见。输入不合法则报类型或数值错误。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 04_月球数据/screen_truth/verify.py
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B 04_月球数据/screen_truth/bound.py
```

## 从射线到导数

记 $c=\cos\theta,d=\sin\theta$，$\ell,r$ 是相机的水平朝向和横向单位向量。像面点 $y=(u,v)$ 决定一条射线。把 [Camera.project](../../05_算法代码/positive_splat/camera.py) 的分母乘回去，以高程 $z$ 为自变量，水平位置为

$$
H=Dc+du,\quad x=a+bz,\quad
a=\frac{Du\,\ell+Dcv\,r}{H},\qquad
b=\frac{(Dd-cu)\ell-vr}{H}.
$$

表面为 $Z_t(x)=p^\top x+x^\top Kx/2+tV(x)$。代入 $F(z,t)=z-Z_t(a+bz)$，令 $S=F_z=1-b^\top\nabla Z_t$。在 $t=0$ 处记 $C=Z_0(a), B=1-b^\top(p+Ka)$，取

$$
z=\frac{2C}{B+\sqrt{B^2-2C b^\top Kb}} .
$$

该式避开两近数相减，也适用于平面。选取 $S>0$ 的根，小扰动用它初始化一维 Newton，方程残差限为 $2\times10^{-14}h$，并检查交点在片内。固定 $y$ 做隐式微分得

$$
\partial_t z=\frac{V(x)}S,\quad \partial_t x=b\frac{V(x)}S,\quad
f_t(y)=M(x),\quad \partial_t f_t(y)=\nabla M(x)^\top b\frac{V(x)}S .
$$

$M$ 调用 `material(x)`，物方没有预平滑。该方向导数包含交点平移，没有材料自身显式变化。每条射线权重在像面定义，不额外乘投影 Jacobian 或随 $t$ 改变。

### 连续可见性检查

物方计算片 $Q=[-18h,18h]^2$ 是此人工模型唯一的表面。以下检验适用于整个闭支撑 $Y$，包括像元与高斯支撑相加的四角。若局部片外还有物体、表面多层或存在遮挡，需另给可见性模型。

1. 用物方半宽 $L=18h$、$|Z_t|\le L\sum|p_i|+L^2\sum|K_{ij}|/2+|t|\sup|V|$ 界定整个相机深度。要求深度和 $H$ 正。
2. $b(y)$ 是同分母线性分式。因 $H>0$，它在像面矩形内是四角 $b$ 的凸组合。$p+Kx$ 同理。取所有角对点积最大值，再加 $|t|\max\|b\|\sup\|\nabla V\|$ 得到 $1-S$ 上界。$S>0$ 保证每条射线在凸片内最多有一个根，且根在片内部时随 $y,t$ 光滑变化。
3. 要求 $P_t(0)$ 位于支撑内部，并检查整条物方边界都在支撑外。对每条边分 32 段，测试四个有向法线 $e=\pm e_i$，边界限 $m=e^\top q+\mathrm{radius}$。原相机矩阵记作 $A,b_P$，将 $e^\top P_t(x)>m$ 乘以正深度并除以 $D$，间隔为

$$
g(x)=(e^\top A+md\ell^\top/D)x+(e^\top b_P+mc/D)Z_t(x)-m .
$$

每小段至少一个方向须全段 $g>0$。取两端 $g_0$ 的较小值，再扣去 $|e^\top b_P+mc/D|(\max_i|K_{ii}|(2L/32)^2/8+|t|\sup|V|)$，覆盖二次插值误差和运动。因 $P_t(Q)\cap Y$ 非空闭，且其每个原像都在片内、按隐函数定理对 $Y$ 相对开，连通性给出全覆盖。连续余量为正，固定紧支撑内可将导数移入积分。

## 像面点扩散函数与有限像元

设 $G$ 每轴为标准差 $0.75$、截至 $\pm6$ 的归一高斯，$U$ 每轴独立均匀于 $[-0.45,0.45]$，中心模式令 $U=0$。结果是 $(f_t,\partial_t f_t)(q+h(G+U))$ 的期望。每轴支撑半宽为 $6h$ 或 $6.45h$。记 $m_8=\operatorname{erf}(8/\sqrt2)$，$\Phi$ 为标准高斯分布函数。面积模式每轴密度在支撑内为

$$
w(s)=\frac{\Phi(\min(6,s+0.45)/0.75)-\Phi(\max(-6,s-0.45)/0.75)}{0.9\,m_8}.
$$

实现利用对称性和 `erfc` 计算尾差，在 $\pm5.55$ 分段。中心用 64 点 Gauss–Legendre，面积用 $12+64+12$ 点，二维取直积。求积总质量单独检查，不按成功射线重新归一。连续面积可避免把 E015 九点求积当作面积真值。

**尾项。** 有限支撑是明确的参照定义。相对无限高斯，二维删去质量 $1-m_8^2\le2\,\operatorname{erfc}(8/\sqrt2)<2.49\times10^{-15}$。若有全域可见延拓且材料仍在 $[0.03,0.95]$，条件化使均值至多改变 $0.92$ 倍删去质量。若导数全域绝对值不超过 $B_*$，相应上界为 $2B_*$ 倍删去质量。局部可逆无法保证尾外射线存在或导数有界，故不承诺无限支撑导数误差。

## 验证范围与结果

[复算脚本](verify.py) 和 [记录与散列](verification.json) 覆盖每模式 1,080 组。下表为绝对差最大值。GH20 使用独立高斯求积，面积再直积 GL8 均匀节点。GH20 对应无限高斯规则，节点均在有限支撑内，它与主求积共用求交和材料。加密对照为 96 点核心、面积两翼各 18 点。

| 模式 | 加密值差 | 加密导数差 | GH20 值差 | GH20 导数差 | 双侧差分导数差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中心 | 3.00e-15 | 7.78e-16 | 1.00e-15 | 1.77e-14 | 4.81e-10 |
| 面积 | 2.78e-15 | 6.39e-16 | 1.12e-15 | 1.15e-14 | 4.50e-10 |

双侧差分步长 $10^{-5}h$。另在 $t=10^{-5}h$ 逐组取中心与四角，用原相机二维 Newton 和 $-J^{-1}\partial_tP$ 独立核对，位置与位置导数绝对差分别低于 $2.8\times10^{-14}$ m 和 $1.2\times10^{-14}$ m 每单位参数。$t=0$ 两模式的深度下界均超过 44.49 m，$S$ 下界超过 0.189，分段边界间隔下界超过 $0.485h$。还复核四种显式拒绝。面积尾段初查用每翼 8 点、独立像元 GL6，独立导数差最大 $1.68\times10^{-12}$。为减小尾段求积界并加强复查，改为每翼 12 点、独立像元 GL8 后重跑全组。没有改动模型或预定验收线。

[误差推导](error.md) 另给 $t=0$ 时理想求积的解析余项界及浮点检查。加密差、独立差分和余项界分别衡量不同误差，均不提供包含全部舍入误差的严格区间证明。

### 平面解析拓展候选

额外设正视相机、$Z_t=t$。射线交点 $x=\lambda y$，$\lambda=1-t/D$。近 Nyquist 控制取 $M(x)=\sin(k^\top x+0.4)$，$k=(0.8,0.6)\,0.99\pi/h$，$h=0.5$ m，$q=h(0.37,-0.21)$。频率模长接近步长 $h$ 对应的轴向 Nyquist 频率。用完整高斯时，令 $a=0.45h$ 或中心模式 $a=0$，$\operatorname{sinc}(v)=\sin(v)/v$，

$$
I(t)=\sin(\lambda k^\top q+0.4)\exp[-\lambda^2(0.75h)^2\|k\|^2/2]
\prod_i\operatorname{sinc}(\lambda a k_i),\qquad
I'(0)=-D^{-1}\left.\frac{\mathrm d I}{\mathrm d\lambda}\right|_{\lambda=1}.
$$

`verify.py` 的 `control` 直接把该式及解析导数与有限支撑求积比较，值差小于 $5.0\times10^{-16}$，导数差小于 $5.3\times10^{-18}$。此例可独立扩展扫频，不混入 1,080 组，不能据此断言任意高频纹理可恢复。
