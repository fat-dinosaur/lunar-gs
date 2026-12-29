# R336　可以反传的椭球入口与无限尾积分

**首版的旋转、常规交点和积分通过核对，混批交点反传须修复。** 一个有效球单独计算时，交点横坐标对输入方向的导数是 (2,0,0)。加入没有入口的球，即使只取有效点，首版也会返回三个 NaN。[审查与复现条件](REVIEW.md)还列出单位测试空覆盖和近截恰切双归类。

Neon 提出联合核并撰写首版，总控交来固定代码块。02 先登记[问题与指纹](PLAN.md)，独立运行覆盖检查，记录反例后从近截点的白化分解重新实现 [ray.py](ray.py)。两路独立复核分别提供[数值积分基准](independent/quadrature.py)和手算旋转、投影及边界例，均未读首版。公开实现不依赖原块。

## 接口和近截约定

`cast(origin, direction, center, rotation, axes, extinction, *, near=0., level=2., guard=1e-6)` 使用同一世界系的 CPU float64 张量。射线原点和方向各 [B,3]，方向会归一化。中心、局部到世界正旋转、标准差、峰值消光系数分别为 [N,3]、[N,3,3]、[N,3]、[N]。近截距离可为标量或 [B]。采用同一长度单位，消光单位为其倒数。零方向、反射矩阵、非正轴与非有限输入拒绝。训练姿态应先转到正旋转矩阵。

```python
import torch
from ray import cast, extinction_from_alpha

o = torch.zeros((1, 3), dtype=torch.float64)
d = o.new_tensor([[0., 0., 1.]]).requires_grad_()
s = torch.ones_like(o)
beta = extinction_from_alpha(s, o.new_tensor([.6]))
out = cast(o, d, o.new_tensor([[0., 0., 4.]]), torch.eye(3, dtype=o.dtype)[None], s, beta)
x = out.point[out.train_front]
assert x.shape == (1, 3) and x[0, 2].item() == 2.
assert torch.autograd.grad(x[0, 0], d)[0][0, 0].item() == 2.
```

`state` 逐对互斥。MISS 为直线不交，PAST 为出口不晚于近截点或切点已过，TOUCH 为恰在近截点或前方的孤立切触，CUT 为近截点严格在内部，FRONT 为横穿入口还在，含入口等号。只有 FRONT 读 `entry,point,normal`，FRONT 和 CUT 可读 `exit`。其余位置为有限零占位。TOUCH 的切点距离可读 `peak`。入口是射程，轴深须另投影。

只用 `train_front` 训练入口。`boundary` 在近切与近截换支附近冻结表面反传，可见值保留。具体检验是判别余量和离换支的白化距离分别与 guard 加数值缓冲比较，详见代码。带内零反传是明确的优化约定。严格相切一般没有有限双侧导数。体积分、峰值和最小马氏距离平方不受这道门控制。输出为 [B,N]，三维向量再加末维 3，总透射率为 [B]。密集参考核的内存随 BN 增长，未做大场加速。

## 推导与物理含义

令单位方向为 $u$，近截弧长为 $a$，中心为 $c$，$W=\mathrm{diag}(1/s)R^\top$。计算
$$
z=W(o-c+a u),\quad v=Wu,\quad g=\|v\|,\quad j=v/g,\quad
p=j^\top z,\quad w=z-pj .
$$
距近截点 $h$ 处的半径平方是 $\|w\|^2+(p+gh)^2$。设 $D=k^2-\|w\|^2$，正余量时两根为 $a+(-p\pm\sqrt D)/g$。入口外法向为 $W^\top(w-\sqrt D\,j)$ 归一化。先给非正余量安全替身再开方，所有向量乘法只用有限值。形状固定时，交点对射线变化满足
$$
\delta x=(I-u n^\top/(n^\top u))(\delta o+t\,\delta u).
$$
法向 $n$ 与射线趋于垂直时该表达式可发散。测试将它与针孔像素的方向归一化导数相乘，独立对照自动微分。

整个半射线上的峰值为 1 的原核积分及透射率为
$$
L=\sqrt{\pi/2}\,\exp(-\|w\|^2/2)\,\mathrm{erfc}(p/\sqrt 2)/g,
\qquad \tau=\beta L,\qquad T=\exp(-\tau).
$$
壳半径 $k$ 不截断积分。沿同一射线纯消光可加，总透射率用 $\exp(-\sum\tau)$，没有给出颜色次序。`extinction_from_alpha` 采用局部等方向余弦的全中心线约定，$\beta=-\log(1-\alpha)\|1/s\|/\sqrt{6\pi}$。固定 α 改变轴长会同时改变峰值消光。固定物理 β 拉伸物体则光学深度会变。换长度单位时 β 需反向缩放。弱消光请读 `opacity`，直接算 1−T 可能舍入为零。大光学深度可使双精度 T 下溢至零。

## 验证与限制

- CPU PyTorch 2.2.2 下 [8 组测试](test_ray.py)通过。35 个确定性组合含 10 个 FRONT、5 个 CUT、19 个 MISS 和 1 个 PAST。与世界坐标二次方程相比根的最大绝对差 7.11×10⁻¹⁵ m，与独立求积相比线长最大绝对差 6.67×10⁻¹⁶ m。另有恰切、近切、入口和出口等号的手工测试。
- 非空命中在长度 ×0.001 与 ×1000 两种换单位下均通过。双精度 gradcheck 覆盖原点、方向、中心、旋转向量、轴、参考 α、近截距离，包含交点、法向、体积分和总透射率。八球混批恢复 (2,0,0)。仅说明所测光滑点通过。
- 当中心距离 10¹⁰ m、纵向 σ 为 10⁻⁸ m，两根舍入重合。该例被标为边界，无法恢复低于数值精度的几何。缓冲带没有严格误差包络，极端动态范围、超细轴和远尾梯度仍须限制。未测试 GPU、照片训练、拓扑、排序或精度收益。本项仅提供三维场训练与体检可接入的参考算子。下一步在完整训练链中以小批回放核对实际核的表面、光学量与共享参数梯度。

在仓库根目录使用 PowerShell 7 复算。可选的首版审查须另有已核字节指纹的本地文件。

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$conda='D:\conda\miniconda3\Scripts\conda.exe'
$r='06_实验与结果/reviews/R336'
& $conda run --no-capture-output -n py312 python -B "$r/test_ray.py"
# 仅在获准且原块存在时执行
# & $conda run --no-capture-output -n py312 python -B "$r/probe.py" local/imported/response.py
```
