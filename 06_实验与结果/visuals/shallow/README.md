# E030　模拟浅坑的误报、漏报与照明条件

**原生法在 128 个评估组中没有触发平地误报，但 2,048 个浅坑条件中有 676 个未命中。** 其中 555 个被拒绝，121 个通过筛选但报告的深度超出命中区间。双锥法多命中 69 个条件，在平地上误报一次。两幅图分别呈现场景反例与全批分母，全部为已知坑位、宽度的模拟。下文“原生法”指 `native_score`，“双锥法”指 `cone_score`，“原参照”指 `profile_abs`。

### 图 1　同貌平地和反向变化

[中文 PNG](cases-zh.png) · [中文 SVG](cases-zh.svg) · [英文 SVG](cases-en.svg)

![模拟深坑与同貌平地、误报和改光后反向失准的浅坑](cases-zh.png)

**建议图注。** E030 模拟 A 双轨的两个事后反例。**a**，第 196 组沿东西方向通过坑心的真形剖面，竖向放大 6.82 倍。平地 M 在第一轨的同一地面位置模仿深坑 P 的亮度。**b**，Lommel–Seeliger（LS）反射下，双锥法在 M 上误报 14.08 cm。虚拟条件只把第二轨太阳方位转 85°。M 的两张模拟图在两种条件下逐字节相同，已知太阳方向不同，两法均转为或保持拒绝。**c**，同组真实深度为 10 cm 和 20 cm 的模拟坑，改光后两法均由高估进入命中区间。**d**，第 176 组的幂律反射给出相反例子。两种支持分数均上升，10 cm 坑的报告深度却跌破 5 cm。空圆与实菱形分别表示名义和虚拟条件，线段只连接配对端点。比值为分数除以该方法的阈值，超过 1 才触发。

**English caption.** Two post hoc examples from simulated image pairs in E030. **a**, East–west sections through the common centre in group 196. The flat surface M mimics the first-view brightness of the deeper pit P at matching ground coordinates. **b**, With Lommel–Seeliger reflectance, the dual-cone rule reports a false depth of 14.08 cm. Rotating only the second solar azimuth by 85° leaves the simulated pixel arrays of M unchanged but changes the illumination supplied to the estimators. **c**, In the same group both methods move into the acceptable depth ranges for the 10 and 20 cm pits. **d**, In group 176 under power-law reflectance both support scores rise, yet the reported depths fall below the lower limit of 5 cm for a 10 cm pit. Open circles and filled diamonds denote nominal and virtual illumination. Scores are divided by their respective thresholds. A ratio above one triggers a report.

### 图 2　原参照的门槛与强对照

[中文 PNG](batch-zh.png) · [中文 SVG](batch-zh.svg) · [英文 SVG](batch-en.svg)

![原参照的阈值几何、筛选代价、128 组逐组改光对照和双锥与原生法配对差异](batch-zh.png)

**建议图注。** E030 锁定模拟评估。**a**，原参照在每个校准组取 16 个平地条件的最大绝对深度，竖线可重合。第二大值 44.756 cm 为严格门槛，高于两个浅坑命中区间。**b**，2,048 个主要条件的筛选前后命中数。平地误报单独按组计。**c**，每列同一评估组，每种照明各有两个深度、四种反射律，共 8 项。方框为两次命中数相同，浅橙底标出图 1 两组。**d**，每点代表一组，横轴为该组 16 个条件中原生法命中数减双锥法命中数。双锥法的全批命中率高 3.37 个百分点。后三个面板中的双锥对比与照明差异是描述性结果。

**English caption.** Gating and paired performance in the locked E030 simulation. **a**, Each tick represents the maximum absolute depth across 16 flat conditions in one calibration group. The second-largest value, 44.756 cm, exceeds both acceptable depth intervals. This depth threshold applies only to the profile reference. **b**, Hits before and after gating across 2,048 shallow-pit conditions. Flat alarms are counted separately by group. **c**, Each column tracks the same group in both panels. Each illumination setting comprises two depths and four reflectance laws. Squares indicate ties. Shaded columns locate the two examples in Fig. 1. **d**, Each dot is one group. The horizontal coordinate is the native hit count minus the dual-cone count across 16 conditions. Comparisons with the dual-cone rule and between lighting conditions are descriptive.

## 图面约定

两张图使用已揭盲的[锁定配对表](../../replication/E030/tables/)与[实施方案](../../protocols/E030_实施.md)。已知坑位和宽度，用 A 双轨模拟估计深度。图中不重建影像，未调用正演、估计器或相机，未抽新组。图 1 解释同貌平地的误报与相邻深度的失准，图 2 检查这些差异在全部组和原参照下如何表现。

- **事后选例。** 在 128 个评估组的所有平地中找双锥分数法触发的条件，只有一条。固定该组和反射律，画出同组两种光照下的同貌平地与两个主要浅坑深度。选例追踪一次失败，不代表总体。按披露的参数公式恢复真形剖面，平地模仿对象是常规深坑 P。平地两次输入的双图散列应一致。
- **全批比较。** 先在绝对深度轴上对照原参照门槛与成功区间。随后在同一横轴上对齐原生法和双锥法的 128 个组，按两法名义条件命中数之和升序，同值按归档组号升序。每一列只对应一个组。保留所有反向条件及平局，另报平地组误报和拒绝代价。双锥与改光对比均为描述性分析。
- **输出。** 使用 Python 与 Matplotlib，宽 183 mm。中英文分版，各保留可编辑矢量图，另出中文高清 PNG、英文印刷 PDF、分组表和证据索引。

## 从档案读到图面

### 图 1 的两条选择规则

1. **第 196 组。** 双锥法在评估平地中唯一触发，固定 LS 反射。图 1a 只按[参数生成公式](../../../05_算法代码/shape_gate/scene.py)和[已披露抽次](../../replication/E030/draw.json)恢复该组的宽度、中心及常规坑深。中心东距 −0.177032 m、北距 +0.719648 m。沿过中心的东西线，以相对中心东距 $x$ 为横轴，径向高差向上为正。真形为 $z=-d\exp[-x^2/(2w^2)]$，$w=4.238894$ m，$d$ 分别为 0、0.10、0.20、1.760900 m。底色仅区分剖面围成的区域。M 的反照率按第一轨的地表明暗比构造，模拟对象是深坑 P。地表同点等亮不保证两者投影后的原生像素相同。
2. **第 176 组。** 在全部评估组中，只有这一组两法的 10 cm 档命中数同时净减少。两法在 LS 与幂律下都由命中变为失准，Lambert 下由未命中变为命中，混合反射下保持命中。图 1d 选其中两法支持分数同时升高的唯一反射律。保留另一条 LS 反例及所有丢失命中的条件在[数值索引](source.json)。两例均为揭盲后筛选。

| 组号与世界 | 反射律 | 名义槽位 → 虚拟槽位 | 原生输出 (cm) | 双锥输出 (cm) |
|---|---|---|---:|---:|
| 196 平地 M | LS | 39 → 2 | 0 → 0 | 14.08 → 0 |
| 196 真坑 10 cm | LS | 7 → 5 | 19.49 → 7.45 | 22.73 → 7.10 |
| 196 真坑 20 cm | LS | 23 → 24 | 30.64 → 17.47 | 34.46 → 17.29 |
| 176 真坑 10 cm | 幂律 | 41 → 33 | 10.06 → 4.62 | 10.23 → 4.68 |
| 176 真坑 10 cm | LS | 14 → 23 | 13.09 → 3.55 | 11.56 → 2.93 |

组号和槽位沿用零基归档编号。第 196 组 M 在两种照明下的输入影像散列一致。平地法向竖直，只转太阳方位不改变平面的入射余弦，同组的读噪、曝光与纹理也不变。估计器仍会接收改变后的第二轨太阳方向。对有坡度的浅坑，改光还会改变模拟亮度。这里不能把 M 的散列关系推广到真坑。

图中数字区分两类量。门槛以上才按原有深度报告，未过门一律输出零。原生法与双锥法的阈值分别为 0.0008863603 和 0.0015987616，分数定义见[实施方案第 3 节](../../protocols/E030_实施.md)。除以各自阈值仅使触发边界对齐，不能解释为概率、跨法共用的误差尺度或影像精度。第 176 组正好说明分数上升仍可能降低深度精度。全批没有真实像元和独立测高证据。

### 图 2 的分母与反例

前 160 组各有 16 对平地模拟，另 128 组各 56 对，共 9,728 对。每个评估组的主要判据只取 10、20 cm 两档，分别与四种反射律和两种照明配对，组内等权、组间等权。命中要求报告深度落在 $[d/2,3d/2]$ 的闭区间。未触发计失败。平地误报按一组 16 项中任一项触发计，独立单位为组。

- **原参照。** 160 个组最大值中第二大为 44.7561727422 cm，来自校准组 84 的普通平地 F。原参照要求绝对深度严格超过该值。任何可命中的 10、20 cm 估计都会被拒绝。其四次浅坑触发均在第 234 组、均为高估。因此正式比较能判定整个流程的相对改善，无法单靠它分辨两种深度估计器的能力。原生法相对原参照 128 胜、0 平、0 负，预设单侧符号检验 $p=2^{-128}$，固定校准下平均命中率差的单侧 97.5% 下限为 60.4144 个百分点。通过预设相对改善和守门条件，未达主方法 75% 的绝对恢复标准。推断仅针对预先指定的原生法与原参照。
- **强对照。** 原生法比双锥法筛选前多命中 11 项，但拒绝了 432 个原本命中的浅坑，比双锥法多拒绝 80 个原本命中的浅坑，净差变成 −69。双锥法的筛选前值取收缩后的深度，不取未收缩的拟合解。两法的全部拒绝都在名义条件。原生法的 0/128 平地误报组不能推出实际误报风险为零。原生法没有求解异常，9,728 对中仍有 1,116 对胜出解局部终止标志未满足，按方案保留。
- **同组改光。** 两法在 10 cm 与 20 cm 合计的组计数上都没有下降。逐个配对条件仍有退步。下表按组、深度和反射律固定后配对，每行 1,024 项。两个方向的命中都直接从同一配对读取。名义和改光并非独立样本。

| 方法 | 两者皆中 | 仅名义命中 | 仅虚拟命中 | 均未命中 |
|---|---:|---:|---:|---:|
| 原生法 | 356 | 10 | 650 | 8 |
| 双锥法 | 427 | 15 | 572 | 10 |

## 离线重演与审查

[核表与取数](source30.py) · [绘图程序](plot30.py) · [图 2 分组表](groups.csv) · [证据索引](source.json) · [公开分层表](../../replication/E030/details.csv)

数据取自工作树版本 `88795c9`。以[预测锁](../../replication/E030/predictions.lock.json)、[种子锁](../../replication/E030/seeds.lock.json)和[分片清单](../../replication/E030/tables/tables.json)核对输入。只运行[独立评分模块](../../../05_算法代码/shape_gate/gate.py)，另按每行阈值和闭区间重复计票。组表的 `column` 从 1 起算，`nominal` 和 `virtual` 各为 8 项中的命中数，`alerts` 为该组 16 个平地条件中的触发次数。索引内 `by_turn` 按名义、虚拟排列，`lost_conditions` 依次为组号、深度类别、反射律、两个槽位。`native_winner_unsettled` 统计胜出解标志为零的对数。

在项目根目录用 PowerShell 7 执行。`--check` 在内存重算并核对现有交付物。省略该参数会重建图件、分组表与数值索引。英文 `cases-en.pdf`、`batch-en.pdf` 依仓库规则仅留本机生成，缺失时检查跳过。无需相机包或模拟缓存。

```powershell
$conda = $env:CONDA_EXE
if (-not $conda) { $conda = (Get-Command conda.exe -ErrorAction Stop).Source }
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$script = '06_实验与结果/visuals/shallow/plot30.py'
& $conda run --no-capture-output -n py312 python -B -I -X utf8 $script --check
```

- 本次使用 Windows、Python 3.12.13、NumPy 1.26.4、Matplotlib 3.10.9、Pillow 12.2.0、Arial 和 Microsoft YaHei。不同字体或软件环境可能改变图件字节。每幅 SVG 保留 99 个可编辑文字对象。PDF 嵌入字体，图 1 为 183 × 154 mm，图 2 为 183 × 205 mm。建议按双栏宽度插图，中文 PNG 为 300 dpi。
- 全部 9,728 条预测与真值的组号、槽位和影像散列已配对。重算的 160 组八法最大值和分层结果与存档逐字节一致。独立核对三法的逐组误报与命中数。未运行整库复验或重新估计深度。
- 从双语 SVG 反读四条剖面各 301 点，图形坐标还原的径向高差与解析值最大差小于 0.00000003 m。该数只检查图面坐标。另核对 160 个门槛输入、两法共 512 个逐组照明读数及差值分布 128 个点。印刷 PDF 与 SVG 均为矢量。已检查电子缩印、灰度和三种色觉缺失近似模拟，未实物打印。
