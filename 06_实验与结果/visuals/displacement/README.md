# E029　模拟坑向东错位后，整圆亮度误差为何仍会下降

[中文高清预览](displacement-zh.png) · [中文矢量](displacement-zh.svg) · [英文矢量](displacement-en.svg) · [逐像元表](pixels.csv) · [数值索引](source.json) · [重放](source29.py) · [绘图](displacement.py)

**外环有 656 个像元，内圆有 226 个。** 在下图的单个模拟条件中，错位让内圆的每像元平均损失增加 467.637，让外环的每像元平均损失减少 161.179。按像元数加权后，外环多抵消了一点，整圆均方误差从 450.256 降至 450.202，仅降 0.012%。基线是零深度平地。原位估计的误差只有 5.253。以上亮度误差均乘以 10⁶。

![E029 模拟真形与错位曲面、原生双轨像元改善、按点数加权和八组分区比较](displacement-zh.png)

## 建议图注

**模拟坑位置偏移时的亮度误差分解。** E029 开发批，真坑 P。**a、b**，组 6 的模拟真形与向东错位一个宽度参数的提案。剖面过两个坑底，零深度为参考球面。**c**，两期均用名义机位和光照，Lambert 反射，读出噪声标准差 0.002。此条件按结果事后选取。B1 和 B2 每个像元显示零深度的亮度残差平方减去错位提案的亮度残差平方。蓝色表示改善，橙色并标短横表示变差。圆圈和菱形标出两坑底的投影，计分圆心固定于 (48, 48)。**d**，两轨等权汇总，外环的正贡献略大于内圆的负贡献。**e**，全批各组内的 16 个配对条件等权，包括旋转光照和虚拟机位。各组内圆均值均变差，外环均值均改善。8 组中有 5 组整圆均值改善，若仅取两期名义设置则为 0 组。线段连接同组的两个分区均值。c–e 的亮度平方量均乘以 10⁶。

### English caption

**Brightness errors for a displaced pit in the E029 simulation.** **a,b**, The true pit and a proposal shifted east by one Gaussian width in group 6. The section passes through both minima. **c**, Squared brightness error for the flat baseline minus that for the shifted proposal, shown at native pixel centres in two held-out views. The example was chosen post hoc with nominal cameras and lighting in both epochs, Lambertian reflectance and read-noise standard deviation 0.002. Dashes mark negative changes. Circles and diamonds locate the projected minima. The scoring disks remain fixed. **d**, Pooling both views, the more numerous ring pixels just outweigh the loss in the core. The in-place estimate has much lower error than either alternative. **e**, Each group averages 16 paired conditions including rotated illumination and virtual views. Lines join regional means within a group. Squares show the full-disk means. Only 2 of 32 fully nominal conditions improve on the flat baseline, both in group 6. Squared errors and reductions in c–e are scaled by 10⁶.

## 制图约定

**证据任务。** 从[开发记录 B](../../records/E029/B.md)解释一种计分现象。相对零深度平地，错位坑可能让内圆的亮度预测更差，同时凭外环较多的像元取得略低的整圆均方误差。图从地面形状、两幅原生像面、单条件加权分解读到全批的八组差异。所有地形、材质、亮度和噪声都是模拟。只使用归档模型与公开几何，不用实拍像元。

**事后选例。** 在已见 B 表的真坑 P 中，从双期名义机位与名义光照（A 的 rotate 和 B 的 b_turn 都为 0）取内圆改善负、外环改善正且整圆改善正的全部条件。按未取整的整圆改善升序排列，取最小正值，并列按组号、反射律、噪声升序。正负沿用原计划的 ±10⁻¹⁵ 容差。另列另一噪声档和完整分母。选例只解释这一小类现象，不能代表名义条件或整组。

**图面。** 用 Python 和 Matplotlib 制作宽 183 mm 的空间与定量组合图。真形、错位共用正交视角、米制坐标和竖向比例，剖面对照零深度。两幅 B 原生图共用色标，保留半径 12 像素闭圆内所有整数像元及半径 6 的分界。逐像元比较零深度与错位的亮度残差平方，单独标出两轨合计的区域权重。再按原计划对 8 组分别汇总全部条件，组等权。保存英文印刷 PDF、可编辑 SVG、中文 PNG、逐像元表、数值索引和复算脚本。

## 读图与复算依据

### 同一深度，两个位置

按[开发协议](../../protocols/E029_开发.md)、[正演接口](../../../05_算法代码/pit_forward/API.md)及[B 计分计划](../../../05_算法代码/pit_inverse/B_PLAN.md)，实际轨道资料只给出几何。先在模拟 A 两轨上给出输运提案。原位与错位共用这一细化深度，错位只把水平中心向东移动 $w$。三个提案都分别用 A 的两个 40 × 40 窗、同一显式高度场模型和双线性基重新拟合反照率，按 2 × 2 子点积分，正则系数 0.001。预测 B 时冻结所有参数。这里比较形状提案的迁移，未作端到端 3DGS 比较。错位后不作同中心深度误差检验。

以局部东、北为水平坐标，参考球半径 1,737,400 m，径向增量向上为正，深度 $d$ 向下为正。[模拟曲面](../../../05_算法代码/pit_forward/model.py)为

$$z(E,N)=-d\exp\left(-\frac{(E-c_E)^2+(N-c_N)^2}{2w^2}\right).$$

图示真坑中心为 (−0.345, +0.511) m，$w=4.342258$ m，真深 1.938181 m。A 期输运深度为 1.939120 m，比真深多 0.939 mm。a 取相对真坑中心的东距 [−12, 16] m、北距 [−12, 12] m，网距 2 m，青色随深度加深，每层 0.02 m。正交视线从南偏东 22°、仰角 36° 处看向地面，竖向放大 2.4 倍。两坐标箭头各表示投影前 5 m。b 取相对北距 0 的剖面，竖向放大 4 倍。曲面图的观察方向独立于模拟推扫机位。

### 原生像面与计分

[投影](../../../05_算法代码/pit_forward/geometry.py)使用每轨自己的相机。c 保留 96 × 96 模拟窗口的零基坐标，列向右，行向下。两幅图中向东移动都投向左下方。B1 真坑底和错位坑底的（列，行）约为 (47.856, 48.806) 与 (41.579, 49.598)，B2 则为 (49.112, 48.969) 与 (43.363, 49.574)。错位坑底在 B1 落入外环，在 B2 落入内圆。计分圆心一律固定在 (48, 48)，不跟随坑底或得分移动。

以 $y$ 为 B 的无量纲模拟亮度，$\hat y_0$、$\hat y_s$ 为零深度和错位的预测，逐像元量为

$$\Delta=10^6\left[(y-\hat y_0)^2-(y-\hat y_s)^2\right].$$

两轨各有 441 个有效整数中心，距圆心 $r\le6$ 像素计入内圆，其余 $6<r\le12$ 计入外环。阶梯边沿是实际像元方格边界，未插值、平滑、截尾或删除异常值。两图统一用 $\operatorname{asinh}(\Delta/250)$ 映射色彩，范围 [−2800, 2800]，色条标原量，计分使用未经变换的值。B1、B2 各自整圆改善为 −5.718536、+5.826468。按两轨等权或按两个分区的像元数加权，得到相同的整圆改善

$$\bar\Delta=\frac{226}{882}\bar\Delta_{\rm core}+\frac{656}{882}\bar\Delta_{\rm ring}
\approx -119.825460+119.879426=+0.053966.$$

### 选例与分母

[B 表](../../records/E029/B.csv)中两期均为名义设置的 32 个条件，只有以下两个整圆改善。表中行号含标题行。[A 表](../../records/E029/A.csv)取原位输运的基础行，B 列依次为零深度、原位、错位。

| 组与反射律 | 噪声标准差 | A 行 | B 行 | 内圆改善 | 外环改善 | 整圆改善 |
|---|---:|---:|---|---:|---:|---:|
| 6 Lambert，图示 | 0.002 | 4256 | 2912、2918、2921 | −467.637414 | +161.179350 | +0.053966 |
| 6 Lambert | 0 | 4232 | 2882、2888、2891 | −467.210751 | +162.419721 | +1.085836 |

e 按[对照表](../../records/E029/B_contrasts.csv)的真坑、零深度基线、错位提案、双方向合并行取值。每组有两种反射律、两种 A2 太阳方向（名义或转 85°）、两档噪声、两种 B 机位方向（名义或绕天顶转 42°），共 16 个条件。各组共享内部的形状与纹理，B 图像被不同的 A 光照共用。128 个条件只有 64 个不同的 B 输入摘要，统计单位为 8 组。图为描述性分解，未计算置信区间或显著性。

- 全批整圆改善的 58 个条件中，28 个内圆变差，另 30 个内外都改善。错位赢过原位的条件为 0/128。单看内圆不能保证发现错位。
- 全批整圆平均改善 +8.032，组 6 的均值为 +50.090。只保留两期名义设置时，每组还剩 4 个条件，组 6 的均值为 −1.376，8 组总体为 −14.922。只固定 B 方向仍会混入旋转光照。以上均限本批模拟，不能据此证明实景定位或测深精度。

## 重演与审查

数据版本为公库 `5c64773` 中的 E029 档案，A 表归档于 `f4fbfcb`，B 表归档于 `86baebe`。[源数据索引](source.json)列出三张原表的 SHA-256、所选行、投影、每组均值和分母。[逐像元表](pixels.csv)按 B1、B2 分列区段，各段逐行从左至右。`simulated` 为模拟观测，`zero`、`transport`、`shift` 均为预测亮度，`gain_e6` 为上式的 Δ。运行脚本无需联网。

在仓库根目录使用 PowerShell 7 和 py312。仅核对已有图件时，第一条命令不需要相机内核或 SpiceyPy。完整重放另需[公开几何缓存](../../../04_月球数据/repeat_geometry/README.md)和[相机依赖](../../../04_月球数据/repeat_projection/README.md)，在当前进程的 `PYTHONPATH` 提供 SpiceyPy 即可。脚本逐组单进程处理，BLAS 单线程。

```powershell
$conda = $env:CONDA_EXE
if (-not $conda) { $conda = (Get-Command conda.exe -ErrorAction Stop).Source }
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$dir = '06_实验与结果/visuals/displacement'
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/displacement.py" --check
& $conda run --no-capture-output -n py312 python -B -X utf8 "$dir/source29.py" --check
```

去掉 `--check` 时，先运行 `source29.py` 重建表与索引，再运行 `displacement.py` 生成图件。只需排版或生成本地 `displacement-en.pdf` 时可直接运行后者。PDF 依项目规则不入库，缺少时绘图核对会跳过该文件。重放依赖 Windows、Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1、SpiceyPy 8.4.0。制图使用 Matplotlib 3.10.9、Pillow 12.2.0、Arial 和 Microsoft YaHei。不同平台、字体及数值库版本可能影响字节一致性。

| 核验对象 | 本次结果 |
|---|---|
| [归档核账程序](../../../05_算法代码/pit_inverse/compare.py) | 检查 4,608 行 A、3,840 行 B 及分组散列，重算 729 条对照记录与存档逐字节相同。另由 B 原表配对重算八组三个区域的均值。 |
| [A 拟合与 B 预测](../../../05_算法代码/pit_inverse/holdout.py) | 保留 A 期已封存深度，只重放真坑 128 条件 × 三个提案。384 行全字段相同，包括模拟输入、A 反照率、B 预测的散列和三个区的 MSE。未重跑 A 深度搜索或其余世界。 |
| 像面与剖面 | 独立读取 882 条像元，三种预测散列一致。反读双语 SVG 的每轨 441 个矢量方格，位置、分界、负号短横和色标一致，8 位通道取整误差至多半级。两条剖面各 449 点，反读高度与解析式最大绝对差小于 0.00000004 m。 |
| 印刷与预览 | 183 × 198 mm，英文 PDF 内嵌字体，双语 SVG 各保留 141 个文字对象，无栅格层，中文 PNG 为 2161 × 2338 像素、300 dpi。核过文字边界、SVG 渲染、PDF 彩色与灰度缩印及红、绿、蓝三类色觉缺失近似模拟。150 mm 缩印时灰度短横偏小，推荐 183 mm 宽排版。未实物打印。 |
