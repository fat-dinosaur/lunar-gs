# R193 · 加密观测，还是改变照明？

**固定相机看同一个 2 m 高斯凸起。** 只把光源的东分量反号，存在一种共用材质能让凸起和平地在允许误差内给出相同读数，任意加密采样也无法保证排除平地。换成指定的新光向，只在西、东两处各读两次，就能区分已知的凸起、平地和凹坑。两个结论的反射条件和核约束见下文。

[中文矢量图](relight-zh.svg) · [English SVG](relight-en.svg) · [中文预览](relight-zh.png) · [图源](plot193.py) · [数值复核](model193.py)

![固定 A1 平行视向。镜像光与改灯下同一凸起的对数反射比，西东两处积分足迹，镜像光的全域误差上界和改灯后三种已知地形的对比区间。](relight-zh.png)

## 建议图注

**改变第二次照明后，两处复照足以区分三种已知地形模板。** R193 人工平行成像模型，限定直接光和无折叠投影。**a**，单位向量的水平投影，北上东右。箭头从地面指向 A1 相机 v、第一光源 s、镜像光源 m 或新光源 t，标注为仰角。**b**，同一凸起在两种光源组合下的纯 Lommel–Seeliger（LS）响应。颜色表示 q，即第二次相对第一次的对数反射比减去平地对应值。两面共用色标。绘图视点方位 158°、仰角 29°，正交投影，只有显示高度放大 12 倍。**c**，西、东两处半径 0.50 m 的参考平面圆盘及单像素投影。每处两次照明共用同一积分核。**d**，沿 b 中虚线所在的射线剖面，圆点和方点标出两条中心射线的 q 值。两点西减东的无误差对比为 0.07423 和 0.13807。**e**，镜像光与纯 LS 下，存在同一张平滑正材质图，使指定紧视场内平地和凸起达到相同读数所需的逐项对数误差小于 0.009356，低于允许值 0.01。**f**，改灯后，允许每次照明在全景采用固定的 LS 与 Lambert 非负混合。计入四项最坏误差后，平地可达区间为 [−0.04, 0.04]，两种起伏的保守区间在 ±0.054 判界之外。图示为条件性工作证明，未使用月面影像。

### English caption

**Two sites under a changed light distinguish three known terrain templates.** In this synthetic model the A1 parallel view is fixed. **a**, Horizontal components of unit vectors towards the camera and lights. Angles denote elevation. **b**, The same Gaussian mound under the original light s followed by its east–west reflection m or a redesigned light t. Colour encodes the pure Lommel–Seeliger (LS) log reflectance ratio relative to flat ground. The display uses orthographic projection from azimuth 158° and elevation 29°, with 12× vertical exaggeration. **c**, Each site admits a positive kernel within the 0.50 m disc. Its weights and mass match across lights. The quadrilateral shows one projected pixel. **d**, Central rays give noise-free west-minus-east contrasts of 0.07423 and 0.13807. **e**, For the mirror pair and pure LS, a smooth positive albedo shared by a mound and a plane can make all readings compatible over any given compact field, even with arbitrarily dense sampling. The error bound follows from all admissible slopes, with a required log error below 0.009356 per reading. **f**, With the new light, each image may have its own spatially constant nonnegative LS–Lambert mixture. Log errors of up to 0.01 per reading leave the attainable flat interval and both conservative relief bounds on separate sides of the two cutoffs. No lunar imagery enters this construction.

## 数字怎样连接

### 方位与地表

三种候选为 $z=0$ 与 $z_\pm=\pm2\exp[-(E^2+N^2)/2048]$，水平坐标和高度单位均为 m。中心、尺度、振幅都已知。方向来自 [A1 中心几何](../../../04_月球数据/ratio_geometry/vectors.json) 的 `k=0, views[0]`，按东、北、上归一化。方位从北顺时针量取。v 方位 93.395°，s、m、t 分别为 31.339°、328.661°、304.979°。t 的东分量为 −0.75，对归一化轴 (0, 63, −77) 的投影与 s 相同。这是设计的光向，未检验实际时相可达性。

图 b 绘出世界坐标 $|E|,|N|\le64$ m，网线间隔 8 m，标尺沿基底东西向。面色图层在方形地表投影以外透明，域内无掩膜、材质纹理或附加晕渲。显示视点与物理视向 v 分开。参考平面位置 $u$ 上的射线在地表水平坐标 $X=u+z(X)v_h/v_U$ 求交。虚线取 $u_N=0$、$-63\le u_E\le63$ m，图 d 向两侧延伸到 ±80 m。W、E 对应 $u_E=\mp32$ m，凸起交点的实际东坐标分别是 −31.531 和 32.456 m。图 c 在 u 平面分别放大，两圈独立居中，坐标方向同 a。内框由雅可比前两列的逆作用于半像素方框得到，最远角半径 0.445488 m。它是允许的足迹示例，未假定均匀权重。

### 中心射线与积分读数

对同一位置的坡度 $p=\nabla z$，令 $i_j=s_{jU}-s_{jh}\cdot p$、$e=v_U-v_h\cdot p$。图 b、d 取 $f_j=i_j/(i_j+e)$。对数均为自然对数。

$$
q(p)=\ln\frac{f_2(p)}{f_1(p)}-\ln\frac{f_2(0)}{f_1(0)},\qquad
C=(Y_{W,2}-Y_{W,1})-(Y_{E,2}-Y_{E,1}).
$$

Y 是含误差的对数亮度，$C_0$ 为误差置零后的 C。两位置作差可消去每灯全景正增益。对于纯 LS 中心射线，$C_0=q_W-q_E$。镜像光的两点为 +0.036913 和 −0.037313，改灯后为 +0.066830 和 −0.071238。改灯时平地的原始对数反射比为 −0.212663，减去这个常量后才能按图 b 的正负解读。对有限足迹，先按核积分亮度，再取对数。积分比是按分母亮度加权的点比平均，不能直接平均 q。

### 为什么两项结论可以同时成立

**镜像光下的存在例。** 对任意给定的紧视场，可先选定一张两个世界共用的正光滑材质图。按[证明第 3–4 节](../../reviews/R193/PROOF.md)，利用斜视下同一射线在两面上的交点不同，让材质对数差抵消两次反射偏差的平均。两世界每灯的逐射线对数亮度差绝对值成为 $|q|/2$。再取两世界读数的中点，所需逐项误差为 $|q|/4$。图 e 按北向坡度划分 256 段，每段包住容许的东向坡度，阶梯线给出这项误差的上界。最大上界小于 0.009356。比值的全域界可传到正核积分，同一次测量在两个世界使用相同的核即可，此处不要求两次照明共核。这里可令曝光已知。图 b、d 未生成任何材质图，图 e 也未把某次抽样当作存在性证明。

这个构造没有预先限制材质对比度或梯度。它只需要一对兼容世界，未要求三种地表同时兼容。结论依赖 LS。改用纯 Lambert 并在图 c 两处跨灯共核，同一镜像光下已有 $|C_0|>0.10017$ 的起伏保证。

**改灯后的统一保证。** 每处两次照明共用同一非零正核测度，西、东两处之间可不同。仅支撑相同并不足够，交换权重即可在平地上误报，见[第 6 节](../../reviews/R193/PROOF.md)。每灯的 LS 与 Lambert 混合系数非负且不同时为零，空间恒定，灯与灯之间可变。正材质因子可随空间变化，须跨灯固定。图 f 上排是无误差区间，下排向两端各扩 0.04。凸起满足 $C_0>0.108853$，含误差仍有 $C>0.068853$。凹坑取反号。平地 $C_0=0$，含误差可达整个 [−0.04, 0.04]。取 $C>0.054$ 判凸起，$C<-0.054$ 判凹坑，其余判平地。最小保证余量为 0.014。小图标取三个模板的中心截面，仅标识类别。

这些界不依赖误差独立性，没有统计误报率含义。它们不覆盖一般地貌、随位置改变的混合权重、相机漂移或阴影，也不提供真实月面分类精度。

## 离线复算与审查

图件依据 [R193 预案](../../reviews/R193/PLAN.md)、[工作证明](../../reviews/R193/PROOF.md)、[区间程序](../../reviews/R193/bounds.py)和[原始端点](../../reviews/R193/bounds.json)，锁定至 `768b5625bddbdcbe07c59f0cf8b3d72ede56cf76`。方向与雅可比所在版本为 `4dcf60d47d52d6d05c27ff336f287e2125e463b8`。文本按 LF 取 SHA-256。数值模块核对五项输入，重放整数向外取整证书并与存档逐项比较。

- [source.json](source.json) 保留输入散列、方向、方位仰角、像素角点、三类模板的两条中心射线、未归一化的反射比对数、q、点值对比及证书端点。下标顺序为西、东。点值例与改灯混合界分开保存。
- [profile.csv](profile.csv) 给出 321 个参考平面东坐标、世界交点和两条纯 LS 曲线。步长 0.5 m。
- [envelope.csv](envelope.csv) 给出 256 个北坡度分段和每段镜像光 $|q|$ 的向上取整上界。图 e 横坐标乘 100，纵坐标除以 4。端点为外包，不能把计算上界区间的左端当成真实最大值的下界。

在仓库根目录用 PowerShell 7 运行。第一条 Python 命令仅核对三份数源，第二条在内存中重绘并比对，最后一条用于生成文件。英文 PDF 保留在本树 `local/relight193/relight-en.pdf`。该文件存在时也纳入比对，缺少时可独立核对全部公开产物。

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$dir = '06_实验与结果/visuals/relight'
$conda = $env:CONDA_EXE
if (-not $conda) { $conda = (Get-Command conda.exe -ErrorAction Stop).Source }
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/model193.py"
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/plot193.py" --check
& $conda run --no-capture-output -n py312 python -I -B -X utf8 "$dir/plot193.py"
```

核查环境为 Python 3.12.13、NumPy 1.26.4、Matplotlib 3.10.9、Pillow 12.2.0、psutil 7.2.2，字体为 Liberation Sans 和 Microsoft YaHei。字体替换、数值库或绘图版本变化会影响字节比对。

**审查记录。** 先按预案和方向独立复算，再对照证明和区间程序。另一轮先看缩印，后核数字。321 点独立复核最大残差低于 $8\times10^{-15}$，视向、标尺、读数顺序和 256 段最大界一致。按独立建立的正交基及法向点积，在每面 15,129 个位置核对最近显示像素，镜像光与改灯两幅的最大颜色通道差分别为 2 和 3（8 位）。两版 SVG 各有 103 个文字元素，曲线和标记可编辑，仅两块连续面色以 1,020 × 528 像素内嵌。中文 PNG 为 2,161 × 2,055 像素，300 dpi。英文 PDF 为 183 × 174 mm，嵌入 TrueType 子集。建议按 183 mm 全宽使用。已检查 SVG、PDF、缩印、灰度及绿色觉缺陷模拟。灰度下用 d 的线型、点形及 f 的文字核对符号。未做实物打样。此处复核范围为图形、几何与数值，未作理论原创性判断。
