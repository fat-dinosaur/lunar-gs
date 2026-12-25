# E017　像方模糊下的逆投影插值对照

[登记](PLAN.md)于 a9ff979，实施版本 4846a35。原始算法只读投影格 $P,\dot P$、固定探测器坐标 $q$、物方格距 $h$ 和像元模式。没有相机类、真交点、精确投影雅可比或材料导数输入。两法均允许负权和反算相位。下面的数值只用于开发自测，未覆盖正式试验。

~~~python
# 将 05_算法代码 放在 sys.path。
from psf_baseline import fit, METHODS, Rejected
kernel = fit(P, dP, q, h, area=True, method="inv_high10")
value, tangent = kernel.apply(material)
~~~

$P,\dot P$ 的形状为 (行数, 列数, 2)。材料格列沿 $u$ 增长，行沿 $v$ 增长。index 为行列下标数组，w、dw 分别与对应行列处的亮度作内积。索引同时保留值或导数任一非零的格点。输入应覆盖完整求积足迹。失败抛出 Rejected，不裁去困难射线，不改用其他方法。

## 几何和亮度权重

- **inv_cubic4** 采用 Keys 三次卷积，参数 $-1/2$。每轴用三次 Hermite 插值，内点斜率取中央差分，两端用二次单侧差分。每条射线的投影和材料插值最多各用 4×4 个格点，Newton 迭代中访问位置可变化。该选择确保一阶导数跨网格线连续，可精确再现每轴二次。一般三次多项式不精确。登记的逐格三次 Lagrange 会使相邻格在节点上可能导数不一致，故采用已列的连续变体。
- **inv_high10** 用九次 not-a-knot 插值样条。以单位矩阵作为插值数据，一次构造所有原始样点对应的样条基。每轴每位置有十个活跃 B 样条系数。求出这些系数需全格，因此一个 37×37 材料窗可有 1,369 个非零合成权重。其可读信息类型相同，实际支撑、代价和边界假设不同。

记 $s=(s_u,s_v)$ 为从零开始的连续格索引，$\phi_i(s)$ 为上述张量积基，$z_i=(P_i-q)/h$。对于每个无量纲屏幕求积偏移 $\xi_r$，解 $\sum_i \phi_i(s_r)z_i=\xi_r$。用中央格点及一步差分的仿射逆初始化，批量 Newton 校正。迭代试步可以投影回网格内部，但所有射线都须满足原方程。若中心差分或所访点的雅可比退化、方向翻转、条件数大于 $10^8$、十步内未收敛、解贴外边界或分割恒等式失败，则拒绝。没有证明整幅网格唯一可逆。

令 $J_r=\sum_i z_i\nabla_s\phi_i(s_r)^\top$。固定 $q$ 和 $h$，材料在原格点处不变。交点变分和组合权重为

$$
\dot s_r=-J_r^{-1}\sum_i\phi_i(s_r)\dot P_i/h,\quad
w_i=\sum_r m_r\phi_i(s_r),\quad
\dot w_i=\sum_r m_r\nabla_s\phi_i(s_r)^\top\dot s_r.
$$

实现见 [inverse.py](inverse.py)。residual 是最后一次所有射线两坐标的最大绝对屏幕残差除以 $h$，容差为 $5\times10^{-13}$。condition 取初值与全部迭代访问的 $2\times2$ 几何雅可比最坏二范数条件数，与矩约束协方差条件数的含义不同。steps 为整批 Newton 校正次数，仿射可为零。

## 探测器

[detector.py](detector.py)将高斯偏移和像元偏移相加。每轴在 $[-6h,6h]$ 对 $\sigma=0.75h$ 的截断高斯用 128 点 Gauss–Legendre 生成离散正测度。面积模式再独立叠加 $[-0.45h,0.45h]$ 均匀分布的 48 点求积。对一维离散测度用正交多项式三项递推，经对称三对角 Jacobi 矩阵压缩为 32 点。取两轴张量积，预先去掉联合质量低于 $10^{-19}$ 的节点再归一。筛选只涉及固定探测器分布，不涉及场景或算法表现。

| 模式 | 保留射线数 | 舍弃质量 | 轴上方差除以 $h^2$，近似 |
|---|---:|---:|---:|
| 中心 | 880 | 1.72e−18 | 0.5625 |
| 面积 | 872 | 9.39e−19 | 0.6300 |

没有将截断高斯当作无限高斯。独立测试的标准正态偶矩从 $M_0=1$ 出发，以 $M_k=(k-1)M_{k-2}-2\cdot8^{k-1}\varphi(8)/\operatorname{erf}(8/\sqrt2)$ 递推，其中 $\varphi$ 是标准正态密度。再缩放并与均匀分布矩卷积。离散测度及小质量筛选会造成有限误差，低阶矩精确性不能充当任意纹理的求积误差界。

## 自测证据与局限

[单测](test_baseline.py)含仿射解析矩与变分、节点可微性、异常拒绝及逐权差分等 12 项。仿射例使用非方形格、非零平移和矩阵变分，分别查零至二次、零至九次线性形式的幂，亮度和变分绝对误差最大约 7.22e−16。

[开发程序](audit_dev.py)取 E015 的第 2 个表面、第 3 个视角。第 3 个相位取五档，第 6 个相位取最粗一档，各含三种扰动。每法每模式 18 次，合计 72 次中心或面积请求，全部成功。两侧步长 $10^{-5}h$。各列均为该组最大绝对差，沿用原扰动参数尺度，完整记录见 [dev.txt](dev.txt)。

| 方法 | 模式 | 解析导数与差分 | 32 和 48 点亮度差 | 32 和 48 点导数差 |
|---|---|---:|---:|---:|
| inv_cubic4 | 中心 | 2.92e−10 | 1.01e−5 | 3.49e−4 |
| inv_cubic4 | 面积 | 1.84e−10 | 1.54e−5 | 3.32e−4 |
| inv_high10 | 中心 | 2.57e−10 | 1.36e−13 | 6.31e−12 |
| inv_high10 | 面积 | 1.58e−10 | 4.37e−13 | 1.70e−11 |

双侧差分查的是固定数值求积的导数。低阶插值基只有一阶连续，跨格线的导数求积对节点数敏感。两种节点数的差只是敏感性指标，不能解释为严格误差界。保留原 32 节点实现和不利诊断，不能将局部三次法的全部误差归于插值。

[原 R044 两余弦材料](../../06_实验与结果/reviews/R044/cases.md#匹配核也能反向)的 20° 平面改用本实验截断像方高斯。无噪声真升高 10 mm，以截断正态特征函数与方像元 sinc 计算真亮度和真导数。地面和探测器频率最高分别为各轴奈奎斯特界的 95.49%、91.46%。正交相机下两法对八个确定性像元均未翻号。面积模式第一次更新分别为 +7.155 mm、+8.433 mm。改为 64 点求积后为 +7.942 mm、+8.433 mm。中心模式三次法从 +3.969 mm 变为 +5.282 mm。该例的实际光学目标已改变，不能把它与 R044 的物方核结果作同目标排名。

[计时](bench.py)在三组 E015 开发相机、八个相位、中心和面积各一次，单核每法 48 次。首次本机均值约 4.17 ms、6.26 ms。两法各 2,160 次外推合计约 23 秒，仅含求权调用。未执行整个网格，耗时会受机器和库影响。

## 从根目录重放

~~~powershell
$p = '05_算法代码/psf_baseline'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
& $conda run --no-capture-output -n py312 python -B -m pytest -q -p no:cacheprovider "$p/test_baseline.py"
if ($LASTEXITCODE -ne 0) { throw 'unit tests failed' }
$lines = & $conda run --no-capture-output -n py312 python -B "$p/audit_dev.py"
if ($LASTEXITCODE -ne 0) { throw 'development checks failed' }
if (($lines -join '|') -cne ((Get-Content -LiteralPath "$p/dev.txt") -join '|')) { throw 'output changed' }
& $conda run --no-capture-output -n py312 python -B "$p/bench.py"
~~~

环境为 Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1。不同数值库的逐字输出可能变化，先对比各项误差与验收条件。
