# 用共享亮度和坡面余弦比联合估计高度

**研究原型，暂不替换立体基线。** [冻结复核](RESULTS.md)中，大视角配合大光照差能恢复一部分坑深。小光照差下起伏被抹平，窄基线下即使保住局部起伏，绝对高度仍可能偏离。[先验协议](PROTOCOL.md)的综合判据未通过。

## 先看输入

~~~python
from lunargs.illumination import estimate

result = estimate(images, angles_deg, gsd_m, sun_directions,
                  max_abs_m=3.0, increment_m=0.10)
height_m = result["height_m"]
~~~

[求解器](../src/lunargs/illumination.py)只读当前小块的影像和标定。灰度必须跨帧在同一线性尺度上，可用 NaN 明示缺测。每幅分别拉伸直方图会改变太阳余弦比。解析测试覆盖 ±3 m 双目、±12 m 三目与回退接口。范围为对称闭区间，含至少两个完整增量，增量仅供初始匹配与端点标记。以下约定决定符号。

| 输入 | 含义 |
|---|---|
| images | V×H×W，灰度 [0,1]，行方向已对齐，主点同居中，水平轴对应同一地图方向 |
| angles_deg | 长 V 的带符号正交角，正角表示观测者在地图 +x 侧 |
| gsd_m | 正视采样间距，m/px，地图与探测器采用同一间距 |
| sun_directions | V×3 各景指向太阳的局部矢量，内部归一化。x 向右，y 随行号增大，z 向上。高度角 e、从 +x 向 +y 的方位角 a 给出 $(\cos e\cos a,\cos e\sin a,\sin e)$ |

输出沿用 [matching](../matching/README.md) 的 height_m、valid、confidence、saturated，并附 mode 和 iterations。初始立体估计提供有效掩膜，最终高度在其外为 NaN。端点半步以内标记饱和。置信度为原始匹配分除以 $1+|\Delta z|$（变化以格距为单位），饱和处为零，未作概率标定。整体回退时 mode 以 matching_ 开头且逐格原样返回基线。

## 高度、光照与投影如何关联

令 $z=h/g$ 为以格距计的高度，$p=D_x z,\ q=D_y z$ 为复制边缘的中心差分，未归一化法向 $n=(-p,-q,1)$。单次散射的理想朗伯亮度 $I_i=\rho\,s_i^\top n/\|n\|$。记 $\bar s$ 为各单位太阳向量的算术平均。用一张亮度 $b$ 表达平均光源下的外观，所有相机共享，当前预测为

$$
v_i=b\frac{s_i^\top n}{\bar s^\top n}.
$$

在所有点均受光时，反照率和法向长度从比值中消去。没有按景自由亮度或独立法向图，因此改动坡度也会改动高程。未显式估计绝对反照率。分子分母均以 0.10 截断避免试探步发散。消融固定比值为 $s_{iz}/\bar s_z$，保留相同初始化、几何、自变量、正则和优化器。

地图列 j、探测器中心 $c=(W-1)/2$，相机角 $\theta_i$。地图微元沿水平方向投影到

$$
u_i=c+(j-c)\cos\theta_i-z\sin\theta_i,\qquad
J_i=\cos\theta_i-p\sin\theta_i .
$$

权重为正向覆盖量 $\max(J_i,0.1)$ 乘探测器坐标高斯核。将 $v_i$ 乘权重后投至传感器，再除以总权重加 $10^{-12}$，形成预测灰度。高斯标准差 0.72 px，横向取 floor(u)−3 至 floor(u)+4，纵向作半径 3 的反射卷积。它近似探测器积分和模糊。单层地图微元共享高度场，没有逐射线排序或透射率合成，不能处理多层遮挡。视场内固定列满足 $|j-c|\le c\cos\theta_i-(h_\mathrm{max}/g)|\sin\theta_i|-2$，避免根据残差动态删除像元。

定义 $\psi_\delta(t)=\delta^2(\sqrt{1+(t/\delta)^2}-1)$。数据项为各景固定列上的 $\psi_{2.5}((\hat I-I)/0.015)$ 之和。横纵两轴分别累加正则

$$
\lambda\left[\sum \psi_{0.12}(D^+z)/0.20^2+
\sum \psi_{0.06}((D^+)^2z)/0.08^2\right]
+\sum (D^+ b)^2/(2\cdot0.07^2).
$$

$D^+$ 为前向差分。$\lambda$ 按[开发 3 决定](SELECTION.md)取 0.25。初始匹配在缺边处以邻近有效高度延拓，灰度以投影取样均值初始化。高度用 tanh 限界并做可逆的余弦频域预条件，参考亮度限于 [0,1]。L-BFGS-B 以解析梯度联合优化，最多 100 步。解受局部极小值、边缘延拓与步数影响。

回退条件包括基线无支持、任意 NaN 或灰度达到 0/1、太阳向上分量低于 0.5、观测角绝对值超过 35°、最大太阳方向离均值范数小于 0.02、固定传感器窗口不足 6 列、求解异常或最终有效格出现 $s_i^\top n\le0.1$ 或 $J_i\le0.1$。触发回退不代表原立体在该条件下可靠。达到迭代上限仍保留估计，另看 iterations。

## 为什么会出现两种失败

**光照差小，起伏会被正则压低。** 以下是看完结果后的解析诊断。对无纹理、平坦且反照率约 0.33 的小块，暂忽略模糊、参考亮度正则、遮挡与边界。只考察沿 y 的小幅正弦高度 $z$，角频率 $k=2\pi/16$ rad/px。双目未知共享灰度，线性化后消去沿 $(s_{1z},s_{2z})$ 的分量，留下一项亮度差约束。令 $d=s_{2y}/s_{2z}-s_{1y}/s_{1z}$。局部信息量与正则曲率近似为

$$
D=\frac{(0.33/0.015)^2d^2\sin^2 k}{1/s_{1z}^2+1/s_{2z}^2},\qquad
R=0.25\left[\ell/0.20^2+\ell^2/0.08^2\right],\quad \ell=2-2\cos k .
$$

中心差分产生 $\sin k$，前向差分模方为 $\ell$。二次近似下，若无噪声观测来自真实振幅 $a_0$，最小化 $D(a-a_0)^2+Ra^2$ 给出 $a/a_0=D/(D+R)$。代入[开发协议](PROTOCOL.md)的太阳角，静光信息量为零，小变光的理论保留率约 0.185，大变光约 0.892。这里只描述局部光照项，静光实际会回退立体。一般双目也只有一个比值约束，垂直于照明差方向的某些坡度仍不可辨。该例可用无纹理正弦面和不同方位角证伪，不能将保留率当作真实坑深预测。

**光照差大，绝对高程仍可能偏移。** 在无边界且亮度只随 y 变化的连续面上，给高度加常数不改法向，沿 x 投影的平移也不改影像。因此这个常数在上述理想成像条件下无法恢复。引入纹理后，靠视差才能约束该自由度。对称双目一幅存在 0.1 px 的相对水平配准偏差，在 0.5 m/px 下等效高度偏差为 $0.05/(2\sin|\theta|)$ m，±16° 约 0.091 m，±4° 约 0.358 m。这里的配准偏差是独立解析算例。开发生成器没有注入该偏差。下一次检验可预先登记逐图有符号中位误差和去均值误差，若窄基线失败主要是整体平移，去均值后误差应明显下降。

## 与实景工作的关系

[Hemmi 等，2025，第 2.4 节](https://iopscience.iop.org/article/10.3847/PSJ/ae10a4)在月球南极采用多视形状恢复，处理配准、阴影和亮度标定，并以外部高程约束绝对参考。[Bertone 等，2026，附录 A](https://iopscience.iop.org/article/10.3847/PSJ/ae5b70/meta)讨论配准、分辨率匹配，以及反照率与细小坡度互相吸收的问题。两篇原始论文 HTML 于 2026-12-25 UTC 核对。以上公式与求解器为本地开发，没有复现这两套实景工作流，也不主张光照比或联合优化为首创。

真实 NAC 是推扫相机，需要先独立检查局部正交近似、跨行时间变化、视角和太阳方向在地图坐标下的符号、尺度、相对配准与辐射一致性。实际月壤反射随相位和出射角改变，投影阴影可在局部法向朝阳时出现。零值门限无法识别所有阴影。未经处理的原始条带和已经消去视差的正射产品均不能直接套用。本开发未验证真实轨道影像。

## 复算

在工作树根目录用 PowerShell 7 和已有 py312 执行。前两条 Python 命令只做解析单测与记录核对。最后两条完整重放拟合，按绝对误差 $10^{-6}$ m 比较浮点值，迭代次数与离散标记须一致，会受数值库与平台影响。原始记录以排他方式创建，核验不覆盖。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath '05_算法代码/src').Path
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider 05_算法代码/tests/test_illumination.py
& $conda run --no-capture-output -n py312 python 05_算法代码/illumination/audit.py
& $conda run --no-capture-output -n py312 python 05_算法代码/illumination/development.py select --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/illumination/development.py check --verify
~~~
