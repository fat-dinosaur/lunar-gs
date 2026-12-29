# 方法、口径和复算

[返回](README.md) · [预先登记](PLAN.md) · [仅公表检查](verify.py) · [外检与留出](block.py) · [分位口径](tables.py)

## 复算顺序

从本树根目录执行。以下首组仅需 Python 标准库，无图像、缓存或网络。

~~~powershell
$d = '06_实验与结果/reviews/R328'
$py = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/counts/test_check.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/verify.py"
~~~

[独立分位检查](counts/README.md)从 2,484 个块键复原 96 个切片。本层另从逐块值重算纹理分层、R 与 X 判据、模型训练数及中位数、X 逐块增量与留出分母、主站判和事后分解。R 迁移只保存汇总，公表检查只核其支持、模型与判据。已归档的分位或增量按绝对容差 $10^{-9}$ 复查，分母与标志精确一致。

以下需已有 NumPy 1.26.4 与 OpenCV 4.13.0，最后一条仅供有权持有六件原校正输入者使用。指定目录含 A、B、C 与 30、270 的六种组合，如 A_30.npz。路径参数只指向原输入目录。命令不下载任何内容。

~~~powershell
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/lights/check.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/synthetic.py"
& $py run --no-capture-output -n py312 python -I -B -X utf8 "$d/photos.py" --inputs $inputs
~~~

先将变量 `$inputs` 设为允许的六件 T11 文件所在目录。完整重演只读并与公表逐字符核对，换数值库时末位差也会报出。原始生成时后两条分别加 --emit，核验已有结果不要加。输入记录在 [audit.json](audit.json)，含六件文件 SHA-256 及按站眼和信号层的首个失败原因、增量分母。程序不读取点云、深度、真值、分区或其他算法输出。

## 块级估计

[输入程序](photos.py)只解码左右单色、有效标志和原框。每眼 1,936×1,216，16 位容器的 0–4095 DN。先核有效性再裁块，第 $i$ 行第 $j$ 列的左上角是 $(416+64j,32+64i)$。两灯同一数字地址，眼别分开。六对图的全部计划块有效。棋盘切分前不做全图归一、滤波或纹理选择。

1. 用 $\mathrm{asinh}(I/64)$ 的两尺度平滑差取绝对值，平滑核在整数 −6 到 6 上分别归一，标准差 0.8 和 2 px。取 [16,48)² 为模板，在另一灯 [10,54)² 上计算 13×13 个等权 Pearson。中心能量 ≤$10^{-14}$ 无效。另按相同滤波对原 DN 的带通响应取 RMS，两灯 RMS 的较小值用于信号分层。
2. 正反从同一数字块起，不按正向结果挪反向模板。全局最大整数峰在并列时按行优先，峰在搜索边界则不作内插。两个坐标各以相邻三值 $a,b,c$ 求 $(a-c)/(2(a+c-2b))$，要求 $b$ 严格大于两邻且均可算。另需能计算半径 2.5 px 之外的竞争峰。整数、内插都取两向半差。R 要求最小峰 ≥0.20，最小远峰分差 ≥0.04，向量和的模 ≤0.60 px。
3. 干预采用归一化三瓣 Lanczos，权为 $\mathrm{sinc}(u)\mathrm{sinc}(u/3)$，$u$ 为采样地址与查询点之差，$|u|<3$。以浮点 DN 移动，不重新量化。整数干预直接索引。中心估计最多用到块内 [1,63)²，由模板余量 16 减搜索 6、滤波 6、移位 3 得到 1，故延拓不影响估计。X 要求四次干预前后都过 R，增量误差各 ≤0.20 px。
4. 方向敏感的分量云与径向模长分别取分位数。每层计划数 N、可用数 n。若已知 n 个模长而其余值只知非负，第 p 分位的上下界由未知值全部取零或取无穷给出。次序统计量单调，插值仍单调。上界无穷只表示允许任意大值，区间未包含对已知 n 个估计值的误差保障。

## 留出指标

以 48×48 中心区的变换灰度或其两轴中心差分的模为特征，去二维 Hann 加权均值，再乘同一 Hann 窗。DFT 只保留半径 $[1/16,1/3]$ 周/像素的频率 $f$，以该带各自二范数归一得到 $A_f,B_f$。范数 ≤$10^{-10}$ 按零频谱计。定义

$$
S(d)=\operatorname{Re}\sum_f\overline{A_f}B_f\exp(2\pi i f^\top d).
$$

向右移过的第二幅在 Fourier 域有负相位，乘正相位作补偿。此项是加窗后的频带指标，边窗、投影遮挡和换灯会破坏严格移位关系。没有对实拍作对齐后再插值或改动输入。两幅使用同样空间窗，同一站眼的棋盘训练和目标块没有数字像素重合；光源、结构和成像条件仍可能共享。

**公表索引。** [cells.csv](cells.csv) 的 ix、iy 为双向整数峰半差，dx、dy 为可算位移，score、gap、closure 为最低峰、最小远峰差、闭合模长，repeat 与 passed 分别为 R 与 X。xp/xm/yp/one 分别为右、左、下 0.4 和右 1 px，前缀 r 表示新 R，e 表示两次均能内插时的增量误差。空值不计作零。[summary.csv](summary.csv) 各切片的方向分位、模长分位和全体界见[分位说明](counts/README.md)。

[models.csv](models.csv) 中训练色 0/1 取偶/奇，2 为整只另眼。[validation.csv](validation.csv) 的 cross 为隔色留出，other 为留眼，train 为用训练色模型回到本色。target 的 even/odd 指验收色，X 指目标块本身通过 X，仅作分层。delta 为平均对零增量，vs_reverse 为相对反号均差。无模型记空，绝不默认为零移。[gains.csv](gains.csv) 保存 X 拟合器对两种特征的逐块主比较，mag 为梯度幅值，sig 为有符号变换强度。只有两个交错折和整只另眼都足数，每种验收的幅值对零均差 ≥0.001，正逆差 >0，严格胜零超过一半，两交错折分别优于零，才判目标眼通过。左右都过才判站通过。
