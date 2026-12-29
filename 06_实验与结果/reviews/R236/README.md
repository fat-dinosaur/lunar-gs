# R236　从左图切平面到右图，哪一个量能保持不变

**几何复核，2026-12-29。** 左图每个像素放一个高斯。用深度与射线的乘积法则构造切线，左图一阶几何协方差严格为 $\sigma^2 I$。用相邻三维坐标的普通中心差分构造切线，即使所有点都在同一斜平面上，恒等式也会失效。右图有收缩、展宽和剪切三种可能，左图恒等本身无法证明深度或斜率正确。

[核验计划](PROTOCOL.md) · [NumPy 算子](../../../05_算法代码/terrain_splat/src/terrain_splat/tangent.py) · [九项单元测试](../../../05_算法代码/terrain_splat/tests/test_tangent.py)

## 一个斜平面就能分辨三种实现

两台平行针孔相机的主点均为原点，横纵焦距为 4、8 px。右相机沿左相机的 $X$ 轴平移 1 m。左相机系的平面 $Z=4-2X$ 给出轴向深度 $z=4/(1+u/2)$ m。左图主点处放一个几何宽度 $\sigma=1$ px 的高斯。

从左到右取 $u=-1,0,1$ px 的三个点，深度依次为 $8,4,8/3$ m。左图横向走 1 px 时，三个算法预测的局部尺度和几何方差不同。

| 切线的构造 | 左横向尺度 | 右横向尺度 | 左横向方差 (px²) | 右横向方差 (px²) |
|---|---:|---:|---:|---:|
| 对三维点直接做中心差分 | $4/3$ | $2/3$ | $16/9$ | $4/9$ |
| 用深度中心差分估计 $z_u$，再用乘积法则 | $1$ | $1/3$ | $1$ | $1/9$ |
| 用解析 $z_u$，或对这个平面的逆深度做中心差分再换算 | $1$ | $1/2$ | $1$ | $1/4$ |

第二行的 $z_u$ 估计为 $-8/3$ m/px，真值为 $-2$ m/px。只检查左图形状，第二行会通过。右图差异揭示斜率估计偏差。

## 解析切线与两眼 Jacobian

采用同内参、无偏斜的校正平行双目。$u$ 为列，$v$ 为行，分别向右、向下，单位 px。左相机系 $X,Y,Z$ 分别向右、向下、向前，单位 m。右相机中心为 $(B,0,0)$，$B\geq0$。两眼焦距 $f_x,f_y>0$，主点 $(c_x,c_y)$。设

$$
x=(u-c_x)/f_x,\quad y=(v-c_y)/f_y,\quad
r=(x,y,1)^\top,\qquad P=z r,\quad z=Z>0 .
$$

这里 $r$ 的第三分量固定为 1，$z$ 是轴向深度。对于可微的单层表面，定义

$$
T=[t_u,t_v]=z[r_u,r_v]+r[\partial_u z,\partial_v z],
\qquad \Sigma_3=\sigma^2 TT^\top .
$$

$T$ 的每一列保留 m/px 的尺度，$\Sigma_3$ 的单位是 m²。单位化每个切向量会改变核的意义。记左减右视差 $d=f_xB/z$，则右图坐标为 $(u-d,v)$。直接对针孔投影关于左相机系三维点求导，有

$$
J_L=\frac1z\begin{pmatrix}
 f_x & 0 & -(u-c_x)\\
 0 & f_y & -(v-c_y)
\end{pmatrix},\qquad
J_R=J_L+\frac1z\begin{pmatrix}
 0 & 0 & d\\ 0 & 0 & 0
\end{pmatrix}.
$$

由于 $J_Lr=0$ 且 $J_Lz[r_u,r_v]=I$，任何有限的两项深度导数估计都满足 $J_LT=I$。因此 $T$ 秩为 2，$\sigma>0$ 时三维核仅有两个非零主轴。右眼有

$$
d_i=-\frac{f_xB}{z^2}z_i,\quad i\in\{u,v\},\qquad
W=J_RT=\begin{pmatrix}1-d_u&-d_v\\0&1\end{pmatrix}.
$$

一阶投影给出

$$
C_L=J_L\Sigma_3 J_L^\top=\sigma^2 I,\qquad
C_R=J_R\Sigma_3 J_R^\top=\sigma^2
\begin{pmatrix}
(1-d_u)^2+d_v^2 & -d_v\\
-d_v & 1
\end{pmatrix}.
$$

这两式精确描述中心处的**线性化**。有限高斯经过透视除法后通常不再是高斯。核跨越显著曲率、深度突变或接近相机平面时，局部公式不能保证实际足迹的形状。三维核本身奇异，不能直接求三维逆协方差。另加厚度或像面抗锯齿项后须重算投影。

## 中心差分差在哪里

沿 $i$ 轴取步长 $h$ px，记 $z_\pm=z(p\pm he_i)$，$\bar z_i=(z_++z_-)/2$，$\delta_i z=(z_+-z_-)/(2h)$。射线对像素是仿射的，故有精确分解

$$
\tilde t_i=\frac{P(p+he_i)-P(p-he_i)}{2h}
=\bar z_i r_i+r\,\delta_i z,\quad
J_L\tilde t_i=k_i e_i,\quad k_i=\bar z_i/z.
$$

左图几何协方差变成 $\sigma^2\,\mathrm{diag}(k_u^2,k_v^2)$。邻点均在相机前方时，两个均值都等于中心深度才恒等。沿 $i$ 方向三阶连续可微时，$k_i-1$ 和 $\delta_i z-z_i$ 在 $h$ 趋零时均为 $O(h^2)$，固定步长 1 px 不能视为零。

可将原差分列各除以 $k_i$ 来恢复左图恒等，相当于传给乘积法则 $z\,\delta_i z/\bar z_i$。在同一平面上，差分列位于真实切平面，重新定标给出准确切线。更直接的做法是估计逆深度 $\rho=1/z$ 的梯度，用 $z_i=-z^2\rho_i$ 换算。平面上 $\rho$ 仿射，中心差分精确。一般曲面上的两种估计可能不同，跨遮挡、缺测或无效深度时应由上游择取同一表面邻域或标为无效。

## 世界斜率、压缩和可见性

先把世界切平面变换到左相机系。若可写成 $Z=z_0+aX+bY$，斜率 $a,b$ 的量纲为 m/m。令 $D=1-ax-by$，在 $D\ne0$ 且 $z=z_0/D>0$ 时，

$$
z_u=\frac{za}{f_x D},\qquad z_v=\frac{zb}{f_y D},\qquad
(d_u,d_v)=-\frac{B}{z_0}\left(a,\frac{f_x}{f_y}b\right).
$$

相机系的平面斜率、像面深度梯度 (m/px) 和视差梯度 (px/px) 各有换算关系。一般世界高程图还需考虑坐标轴与相机的姿态。$D=0$ 时此射线与平面没有唯一有限交点。

- $|\det W|=|1-d_u|$ 是面积比，沿行的局部有向尺度为 $1-d_u$。$d_v\ne0$ 时还有剪切，主轴宽度由 $W$ 的奇异值决定。$B=0$ 时 $W=I$，双目没有深度视差。
- $d_u=1$ 时右图几何核秩降为 1，不能直接求逆。接近此处时还要检查条件数。$d_u>1$ 表示局部方向翻转。$d_v=0$ 时 $d_u=0$ 与 $2$ 会产生相同几何协方差，单看椭圆会漏掉翻转。
- 即使两处都满足 $W=I$，可见性仍需单独求解。在首例相机下，左像素 $(0,0)$、$(1,0)$ 分属局部平坦的两层，深度为 4、2 m。它们都投到右图 $(-1,0)$，对不透明表面近点遮住远点。实际使用须另做视场、遮挡、排序和边界检查。

## 传感器项放在各自的像面

将几何核与各眼独立的零均值高斯点扩散函数卷积，协方差为

$$
C_L^{\rm obs}=C_L+S_L,\qquad C_R^{\rm obs}=C_R+S_R .
$$

$S_L,S_R$ 均用各自的 px² 表示。将已模糊的左图核推到右图，得到 $C_R+W S_L W^\top$，只有 $W S_L W^\top=S_R$ 时才恰好相同。首例取 $S_L=S_R=I$ px²，正确的右横向观测方差为 $1.25$ px²。直接变换左观测核得到 $0.5$ px²，再加右模糊得到 $1.5$ px²。传感器核能让退化足迹在数值上可逆，无法恢复丢失的几何维度。若直接重采样已模糊的左图纹理，仍须另外处理其既有模糊与重采样影响。

## 接口与复算

~~~python
import numpy as np
from terrain_splat.tangent import stereo_tangent

g = stereo_tangent(
    [0, 0], 4, [-2, 0], fx=4, fy=8, cx=0, cy=0, baseline=1, sigma_px=1,
    left_psf_cov=np.eye(2), right_psf_cov=np.eye(2),
)
print(g.warp, g.cov_right, g.obs_right)
~~~

前三个参数分别为像素坐标、轴向深度、深度梯度，形状依次为 (..., 2)、(...)、(..., 2)，前导维按 NumPy 广播。可选传感器核须为可广播到样本格网的对称半正定矩阵，默认零。有效样本由调用方选取。输出含三维坐标、两列切线、秩二协方差、右图坐标、两眼 Jacobian、视差梯度、有向变换、两眼几何协方差与叠加各自传感器后的协方差。算子不估计梯度或判断遮挡。

从仓库根目录执行以下 PowerShell 命令。

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath '05_算法代码/terrain_splat/src').Path
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python -B -W error -m unittest discover -s '05_算法代码/terrain_splat/tests' -p 'test_tangent.py' -v
~~~

本机单线程 CPU，Python 3.12.13、NumPy 1.26.4，9 项通过。解析比较取绝对及相对容限 $10^{-12}$，非中心曲面的数值差分步长为 $10^{-5}$（像面取 px，三维坐标取 m），绝对及相对容限均为 $10^{-7}$。初检后补查发现精确秩一矩阵 $[1,7]^\top[1,7]$ 在浮点特征分解下可能出现微小负特征值。改用二维半正定条件检验，非负对角项严格检查，相关项上界允许四个浮点相对精度的舍入裕量，回归测试已覆盖。

以上是基础针孔几何、线性协方差传播和合成反例的项目内核验，不主张方法首创。未训练、未接入影像或评估真实仪器，也未证明该算子可以纠正错误初值。
