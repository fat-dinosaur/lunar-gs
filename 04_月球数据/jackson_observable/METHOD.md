# 水平设计的计算与复核

## 复算入口

仓库根目录，PowerShell 7，使用已装的 conda `py312`。需要本地已有固定 Git 对象，不联网，不下载。入口只在本专题目录重建表与图。

```powershell
$dir = '04_月球数据/jackson_observable'
conda run -n py312 python -B -X utf8 "$dir/run.py"
conda run -n py312 python -B -X utf8 -m unittest discover -s $dir -p test_jackson_observable.py -v
```

本轮为单线程 CPU，NumPy 1.26.4、SciPy 1.17.1，使用 threadpoolctl 自检。两图由 Pillow 12.2.0 和系统微软雅黑生成。仅重算主表可用 `run.py --spectra` 和 `run.py --packet`。其后可分别执行 `continuous.py`、`deletion.py`、`interior.py`、`chart.py`。表内一般保留 12 位有效数，系数保留 17 位。不同线性代数库可能在近重奇异值处给出不同向量，复核应以保存的系数、归一约定和直接残差为准。不同字体版本也可能改变图像字节。

主登记 `033da85`、补充登记 `828b891`。后加的删组、内区和 E008 坐标复查均为探索。脚本只通过固定提交 `1632542676c190055984c0da0dd8bfd121532f69` 的 Git 对象读取以下公开材料，按字节列入 [geometry.json](geometry.json) 的 SHA-256 清单。

- E014 [窗心](../next_region/centers.csv)、[光斑](../next_region/spots.csv)、[边](../next_region/edges.csv)。
- E008 [窗心](../lunokhod_sites/centers.csv)、[光斑](../lunokhod_sites/points.csv)、[边](../lunokhod_sites/edges.csv)。
- [P1 盘积分](../laser_support/laser_kernels.py) 的 `stencil`，调用前校验固定散列。其余计算独立实现。没有用历史成绩或参考值做输入。

参照 [原方向和波长口径](../beam_observability/PLAN.md)、[差分推导](../beam_observability/METHOD.md)、[同点复测设计](../validation_design/PLAN.md) 的定义。历史 E008 示例主档为解析 D6，这里统一重算点、解析 D5 与格上 P1-D5，未拼接历史 D6 数字。D5 和格网分别参照 [E008 nominal](../../05_算法代码/double_right_blind/nominal.py)、[E014 observables](../../05_算法代码/jackson_image/observables.py) 与 [Grid.to_es](../laser_support/laser_support.py)。不引入真实掩膜、水平偏移、参考观测和图像数据。

## 1　分母、方向与覆盖

[layout.py](layout.py) 用每层实际不同子键数的乘积复核公开分母，取倒数为 w，分数精确求和。D 的每行在 a 处为 −1，b 处为 +1。关联秩为入边点数减连通分量数。每帧同帧图都连通。孤立点留在全点反例中。相同轨或帧的共同高程偏置被 D 精确消去。

坐标用米，向东为 E、向北为 N。E014 用 1,737,400 m 球半径，东向经差乘窗心纬度余弦，北向用纬差。E008 主表采用公开 east_m、north_m，和经纬度重投影的最大片内差为 0.001491 m 以下。改用经纬度重算 E008 的 38 个联合投影弱样例，增益最大变化约 2.19×10⁻⁵，最大仍为 0.08322。跨轨距离均从经纬度算球弧。邻域以端点最大球面距加半径 2.5 m 为完整双盘半径。方窗交叠仅用平均纬度等距圆柱近似。

每组令 M=Σw，W=diag(w)，d=Dp，p 为端点坐标矩阵。对 diag(√(w/M))d 做 SVD 得条件主次响应，单位为米，适用于单位斜率。最小右奇异向量给弱轴。`unit_axis_ratio` 先把每行 d 除以其长度，只保留方向二阶矩。数值秩用 s₂/s₁ > 10⁻¹⁰，若 s₁ ≤ 10⁻¹⁰ m 直接归零。弱轴在近零或等奇异值时没有稳定解释。`rank_after_channel` 在相应分组内去除通道常量。`independent_after_channel` 是差分空间维数减去通道秩，只讲代数自由度。

对给定误差 e，**零补齐**保留所有原权重，只让组外响应为 0。**条件化**把组内权重除以 M。若 M>0，

```text
G_zero² = Σ组 w e² = M G_cond²
L1_zero = Σ组 w |e| = M L1_cond
```

分组相互不交且完备时，同一波形的平方贡献可加。每组先取不同方向或相位的最小值只给更宽松的模型。若删除部分行并重新拟合干扰项，须在保留行上作投影，不能直接截取全体残差。这里的零只表示诊断贡献，不能把正式缺测的误差记为零。

## 2　单波与未知项

[waves.py](waves.py) 用 f=(sinθ,cosθ)/λ，单位为周/m，θ 北起顺时针。波为 cos(2πf·p+φ)，单位峰幅，各窗局部坐标重复相同试波。方向为 0 至 179.5°，步长 0.5°。波长为 2×2^(j/12) m，j=0…72，另含 6、12、24、40、50、80、100 m，共 80 档。

点核直接算复指数。连续 D5 乘有符号系数 2J₁(x)/x，x=5π/λ，增益取其绝对值。P1-D5 在 129×129 节点上取波形，行向南、列向东，间距 1.5 m，每格西北至东南剖分。H 为圆盘内三角形线性插值权重的积分平均，行非负且和为 1。仅按名义完整支持计算，未用纯余弦的解析系数代替 P1 作用。

```text
z = D H exp(i 2π X f)                    X 为节点的 EN 坐标
A = W^(1/2) [ Re z, −Im z ]
P = I − QQᵀ                              Q 为加权干扰列的正交基
G(φ) = || P A [cosφ, sinφ]ᵀ ||₂
G_min, G_max = σ_min(PA), σ_max(PA)
G_phase_rms = sqrt((G_min² + G_max²)/2)
```

`raw` 无干扰。令 B 为通道指示矩阵经 D 作差。`beam` 用全体 B，`orbit_beam`、`orbit_tilt`、`joint` 分轨分别用 B、d、[B,d]，按 √w 加权拟合。各组用相对 10⁻¹⁰ 截断。联合秩 E008 为 37，E014 为 80。投影消去的是线性干扰子空间，不能解释为已估出真实姿轨或通道误差。`orbit_phase` 与 `site_phase` 无通道项，分别对各轨或各窗独立取相位最小值，再平方求和开方。`site_free` 另外逐窗消去 B。三者共用方向，没有单一弱相位，表中留空。`mass.csv` 再允许方向逐窗独立。

## 3　连续域的保守界

[continuous.py](continuous.py) 的补充计算限于 P1-D5、`joint` 和全窗锁相单波。设 xⱼ 为格点二维坐标，Hₐⱼ 为 a 盘权重。由复指数差的模至多为相位差、圆盘权重的 Jensen 不等式和 (u−v)² ≤ 2(u²+v²)，有

```text
C = Σ边 w Σⱼ (Hₐⱼ + Hᵦⱼ) xⱼ xⱼᵀ
||A(f)−A(f′)||_F ≤ L ||f−f′||₂
L = 2π sqrt(2 λ_max(C))
```

固定正交投影不会放大范数，最小奇异值变化也受同一界限制。E008 / E014 的 L 约为 585.783 / 509.647 m。固定波长角格的频率半径为 2 sin(角半宽/2)/λ。频率环带只需覆盖东半平面，取反可由反相位吸收。方格半径为半对角线。按最近和最远半径仅排除与闭环带不相交的格。格心可在带外，用于有效下界，只有带内点才作上界样例。下界为格心最小增益减去 L 乘半径再减 10⁻¹⁰。超过 0.10 则该格通过，否则细分或报告实际弱例，不收敛须标未决。本次 76 个域无未决。这里是双精度计算加保护量，没有采用严格区间算术。0.10 附近的裕量不能外推到扰动几何。

## 4　有限格网与反例复放

[packet.py](packet.py) 用 128² 非重复节点，周期 192 m，在整数半平面 k_E>0 或 k_E=0 且 k_N>0 取 9 ≤ k_E²+k_N² ≤ 256。每个波矢两列，√2 cos 与 √2 sin，组成 F。系数二范数等于非重复节点 RMS。计算盘均值时补重复边界成 129²，使用实际有限网格 H，无盘跨界。仅**节点**满足这一带限条件，线性插值连续曲面还会产生其他频率。

令 T=HF，c 为窗心 D5 的系数行。单窗找所有光斑均值不变的最大中心响应，解为 cᵀ 到 ker(T) 的正交投影再除以其长度。由柯西不等式达到单位 RMS 的最大值。无约束最大值是 ||c||₂。`packet.csv` 的比值分母即此量。跨窗共享的边矩阵为 W^(1/2)DT，谱按 772 列记录，行数不足时尾部填代数零。这种补零与分组的原权重补零含义不同。共享全点反例取未加权 T 的最小右奇异向量，以绝对值最大的节点带符号归一。`interior.py` 在 T 的弱奇异子空间中最大化候选盘均值，仍在所有点复算，不只报拟合残差。

## 5　表与测试

|文件|复核入口|
|---|---|
|[geometry](geometry.json) · [directions](directions.csv) · [neighborhoods](neighborhoods.csv)|来源、分母、全区及各分组、权重、秩、共位置|
|[spectra](spectra.csv) · [polar](polar.csv)|两区 × 80 波长 × 3 核 × 8 模型。`min_gain` 最弱方向最弱相位，`max_low` 最强方向最弱相位，`max_high` 所有样本最大。绘图表仅存 12 档的整度样点|
|[local](local.csv) · [mass](mass.csv)|12 档逐窗条件与零补齐，80 档逐窗最弱后的全区统计。`weak_mass` 按原窗权重累计|
|[cover](cover.csv) · [drop](drop.csv)|两区各 33 个角域及 5 个环带。另由 [deletion.py](deletion.py) 重拟 6 档删轨、删通道、删或只保留 3↔4 的响应|
|[packet](packet.csv) · [witness](witness.json) · [coefficients](coefficients.csv) · [singular](singular.csv)|逐窗零空间、示例、单位 RMS 系数及共享边矩阵谱|
|[shared](shared.csv) · [共享系数](shared_coefficients.csv) · [interior](interior.csv) · [内区系数](interior_coefficients.csv)|共享全点、内区补查，系数均已按峰值归一|
|[chart.py](chart.py) · [response.png](response.png) · [packet.png](packet.png)|频响图取自 polar、spectra、mass。反例图由系数和公开盘位重放|

[test_jackson_observable.py](test_jackson_observable.py) 固定随机种子 14163，独立做盘切片积分、方向特例、球距、质量守恒、直接加权最小二乘与两列 SVD、连续覆盖样例的实际相位重放、24 m 删组及离散傅里叶逆变换。数值交叉核验绝对容差 10⁻⁸。随机核对仅检程序一致性，连续域的依据是上面的覆盖与变化率界。

本轮 11 项自检全部通过。将两区的主扫描、连续覆盖、有限格点构造、删组和内区检查串行重建，含环境启动及制图用时约 147 s。重建前后 19 件 CSV、JSON 与 PNG 的 SHA-256 均相同。未以独立圆盘裁剪器重复实现全部 P1 权重，交叉核验限于非负性、常量及仿射再现、独立连续盘积分、独立线性求解与系数重放。
