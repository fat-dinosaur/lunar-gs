# 第三幅图换到哪里，才能区分凸起、平地与凹坑？

**R204 与 R208 的人工成像构造。** 前两幅图可以有同一套读数，让凸起与平地都说得通。只给一次补拍机会，复用任一旧视向仍可能遇到这种歧义。把第三视向移到指定的中间位置，配合指定照明，三幅图上的 18 个定制积分就足以区分三个已知模板。关键是两片回投区域在一条带上完全覆盖，在另一条带上互不相交。边界差只有微米量级。

[中文 SVG](third_view-zh.svg) · [English SVG](third_view-en.svg) · [中文 PNG](third_view-zh.png) · [绘图程序](plot208.py) · [方程和自检](model208.py) · [方向、端点及散列](source.json)

![两幅固定的合成原图与三个视向。第三视向的左片经旧视向 2 回到东侧，右片经旧视向 1 回到西侧。西带重叠，东带留缝，定制积分给出分离的判别区间。](third_view-zh.png)

## 建议图注

**在理想平行投影下，中间视向改变了可判别性。** **a**，R204 先固定的两幅合成目标亮度，共用二次对数纹理。允许在读完原图后选择复用哪个旧视向及允许弧上的新光向，仍存在能解释同一组读数的凸起与平地。**b**，R208 选用的第三视向与已知模板。箭头为朝相机方向的东–上投影，按单位上升量绘制。圆点标记参考平面上的两处分界位置。**c、d**，以凸起 H 为参考，以平地 O 为另一候选。右上是第三图中的原带，左图是沿虚线截面的东–上投影。沿紫色虚线在 H 上求交，再按旧视向回投到 O。蓝色左片经视向 2 向东返回，橙色右片经视向 1 向西返回。紫圈处单独放大。中央截面在西带交叠 24.146 μm，在东带留缝 10.285 μm。全带下界取自区间证明。**e**，三对候选分别使用覆盖带与不交带，每带三幅图各测一次。光度比和投影面积的界共同给出判别阈值。每个对数积分允许 0.01 的最坏误差。结果限于指定照明、相机、材料模型及定制的正面积测量，未证明实拍可行。

### English caption

**An intermediate third view separates three prescribed terrain templates under ideal parallel projection.** **a**, Two synthetic target intensities share a quadratic log texture. Even after inspecting the pair, choosing either old viewing direction for a single additional exposure can leave the mound and flat ground compatible. **b**, Viewing directions projected onto the east–up plane at unit rise. Points on the reference plane locate the two cuts. **c,d**, Starting on the view 3 strip, intersect the mound H along the dashed rays and return to the plane O via the old views. The left part travels east via view 2 and the right part west via view 1. Enlarged return edges overlap by 24.146 μm on the central cut of the western strip and leave a 10.285 μm gap on the eastern cut. Interval bounds apply to the entire strips. **e**, Three template pairs, two strips per pair and three views per strip give 18 predesigned positive-area integrals. With the specified lighting and reflectance bounds, the test separates the templates even at a log error of 0.01 per reading. Availability of such kernels from physical camera pixels has not been established.

## 图解与证据边界

### a　先固定原图，再选补拍

图 a 按 [R204 第 1–3 节](../../reviews/R204/PROOF.md) 的被积函数 $\ell_j\exp F(u)$ 制图。两幅目标图共用 $F(u)=u^\top H_F u/2$，尺度 $\ell_1=0.372582$、$\ell_2=0.378381$ 略有不同。$H_F$ 由两组名义视向与光向决定。图中是相对亮度，采用同一线性色标，范围 0.35–1.40。光线参考面东西、南北各 ±64 m，北上东右，显示步长 0.25 m，全部有效。这个步长仅用于渲染。没有读入实拍像元或绘制假想的材质样本。

反例针对任一确定性补拍策略。第三幅只能复用旧视向之一，新光向受两条人工灯弧和向上分量至少 0.35 的约束，第三景增益未知。两张初始目标图先于策略固定，兼容世界的材质可在策略选定后构造，在各自世界内跨三景固定。不能据此说同一对物理世界会对所有补拍选择都产生相同观测，也不能断言真实双轨图具有此歧义。

### b　中间视向与固定候选

记世界水平坐标为 $X=(E,N)$，光线与零高平面的交点为 $u$，所有距离单位为 m。模板为凸起 $z_H=2\exp(-|X|^2/2048)$、平地 $z_O=0$ 和凹坑 $z_P=-z_H$。图 b 右图取 $N=0$，按图框和坐标范围，竖向相对水平放大约 14.88 倍。图 b 左图及 c、d 的射线图均为东–上等比投影，横向位置计算保留北分量。

取[中央名义向量](../../../04_月球数据/ratio_geometry/vectors.json)中 `k=0` 的两组方向，$a_j=v_{jh}/v_{jU}$。新视向采用 $a_3=0.7a_1+0.3a_2$，再将 $(a_3,1)$ 单位化。新光向按 [R208 第 2 节](../../reviews/R208/PROOF.md) 取 $t_U=s_{1U}+v_{1U}-v_{3U}$、$t_N=s_{1N}+(77/63)(t_U-s_{1U})$ 和负东分量。新相机和新光源的单位向量依次约为 (0.143730, −0.011092, 0.989555) 和 (−0.580652, 0.642979, 0.499421)，按东、北、上排列。这个设计没有验证实际轨道或照明时相。

### c、d　沿黑虚线读回投顺序

第三图中的分界点为 $m=(c,y)$。沿过 m 且平行于 $a_1-a_2$ 的直线回投。其北坐标为 $u_N=y-0.04832819(u_E-c)$。**中央截面只在分界点处取北坐标零。** 在全部运算中保留两维坐标。右上图的纵坐标为北距，放大图的纵坐标为直线参数 y。放大图横轴是相对标明原点的东距，左右各 60 μm，纵轴仍是米，两轴比例不同。

令 $P_j^C X=X-a_jz_C(X)$。按 H 从第三图去旧图 j 的映射为 $S_j=P_j^H(P_3^H)^{-1}$。再按另一候选 B 返回第三图得到 $T_j=P_3^B(P_j^B)^{-1}S_j$。图中 B 为 O，所以旧图射线在零平面上的交点也是返回位置。彩色箭头给出从 H 返回平面的方向，图 b 的箭头从地面指向相机。两组射线在空中交叉不代表支撑重叠，判据只看返回边界。

设 $L=T_1m$、$R=T_2m$。左片 $[L,m]$ 经 2 返回 $[T_2T_1m,R]$，右片 $[m,R]$ 经 1 返回 $[L,T_1T_2m]$。取两复合端点之差的东分量 $\Delta=(T_1T_2m-T_2T_1m)_E$。正值给出紫色叠区，负值给出白色缝隙。

| 参考 / 另一方 | 分界东距 c (m) | 权重参数 α (1/m) | 中央 Δ (μm) | 整带保证 |
|---|---:|---:|---:|---|
| H/O | −29 | −0.0115 | +24.146 | 交叠宽度 > 17.88 μm |
| H/O | +34 | +0.014 | −10.285 | 缝宽 > 3.80 μm |
| H/P | −20 | 0 | +10.725 | 交叠宽度 > 6.36 μm |
| H/P | +20 | 0 | −9.851 | 缝宽 > 5.48 μm |

图 c、d 取 H/O 的两条预定带，便于直接读出零平面上的回投。P/O 的核由 H/O 整体中心反演得到，水平双坐标、c 和 α 同时变号，视向和光向不变。左右片的位置也反转，覆盖和不交性质分别保留。不能只把高度改成负号而沿用原带的位置。

### e　从位置关系到 18 个读数

使用理想平行相机、直接光、无阴影、无折叠的三个固定模板。各候选可有自己的 Lambert 与 Lommel–Seeliger 非负混合系数，允许随位置光滑变化，两项不能同时为零。同一候选的材料在三景间固定。已知前两图的相对增益，第三景的整图增益未知。

每块原带取 $d\mu=\exp[\alpha(u_E-c)]\,du$。第三图使用全带，旧图 1、2 各自使用一片，按 $S_j$ 推送并乘入光度权重。覆盖带取参考地形上第三景对旧景反射比的下端点，不交带取上端点。三个正面积积分核均在读数前确定。覆盖或不交要与反射比、雅可比和指数权的严格不等式合用，单靠几何图无法推出数值间隔。见[测量定义与证明第 4–5 节](../../reviews/R208/PROOF.md)。

每项先积分总亮度，再取自然对数。按已知相对增益校正后，记积分为 $M_j$。从带内计算 $Z=\ln M_3-\ln(M_1+M_2)$，再算 $C=Z_{m 覆盖}-Z_{m 不交}$ 消去第三景增益。无误差时，参考候选给出 $C\ge0$，另一方给出 $C<-0.088$。每项对数误差至多 0.01 时，正数之和的对数误差仍至多 0.01，因此 Z 的误差至多 0.02，C 的误差至多 0.04。图 e 标出含误差的保证范围，低于 −0.044 选另一方，高于它选参考。三对中取胜两次的模板入选，平局影响结果、无两胜者或条件不符时拒判。

**限制。** 正面积积分需要定制边界和权重。即使一个很窄的缝隙也可能集中了不可忽略的亮度。这里没有现成像素的无损重建、点扩散、指向或配准误差保证。18 是充分数量，未证明最少。两胜也不能认证真实场景符合模型。全图对应内部工作证明，无真实月面测量或分类结果。

## 复算与审查

基线 `eec555b0979c743a58dc3aca406e48e8cc43ed94`。[R204 区间记录](../../reviews/R204/two.json)及[实现](../../reviews/R204/two.py)固定旧图构造。[R208 区间记录](../../reviews/R208/area.json)及[实现](../../reviews/R208/area.py)提供端点外包与光度判据余量。数值模块按 LF 校验八个输入的 SHA-256，独立浮点求交，逐带抽取 201 个 y 值，检查边界、方向、保线性、复合差和归档区间。图中示例中心值另经独立二分法核对。全带保证引用归档的区间结果，浮点抽样仅用于重绘和查错。本图工程未重跑完整区间证明，未新采集任何数据。

在仓库根目录用 PowerShell 7 运行。第一条 Python 命令检查数源，第二条比对已提交图件和存在的本地 PDF，第三条重新生成图件及本地 `local/third208/third_view-en.pdf`。

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$dir = '06_实验与结果/visuals/third_view'
$conda = $env:CONDA_EXE
if (-not $conda) { $conda = (Get-Command conda.exe -ErrorAction Stop).Source }
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/model208.py"
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/plot208.py" --check
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/plot208.py"
```

核查环境为 Python 3.12.13、NumPy 1.26.4、Matplotlib 3.10.9、Pillow 12.2.0、psutil 7.2.2。字体为 Liberation Sans 与 Microsoft YaHei。软件和字体版本会影响逐字节重绘。图幅 183 × 186 mm，中文 PNG 为 2,161 × 2,196 像素。两幅 513 × 513 目标纹理内嵌，SVG 保留可编辑文字和矢量几何，英文 PDF 已嵌入字体。已在屏幕检查缩印、灰度与绿色觉缺陷模拟，并检查文字越界和重叠。未做纸质打样。
