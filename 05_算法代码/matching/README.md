# 正交多视变分立体基线

[估计器](../src/lunargs/matching.py)以同一地图格点在各观测中的投影是否相符为依据。先把高度逐层投到所有影像，再让邻点共同约束连续表面。算法只用影像、标定和搜索区间。无训练过程，无高斯场输入，无坑形或零平面锚定。

**使用判断**　冻结之后的开发纹理 9 宽角双视中，原五像素扫描与本法的平均逐图高程 MAE 分别为 0.2929 m 和 0.1696 m，三种尺寸的平均坑深绝对误差分别为 0.1624 m 和 0.1531 m。窄角坑深误差反而从 0.6624 m 增至 0.8369 m。见[开发证据与反例](RESULTS.md)。此处仅有模拟与解析检验，地形仍有明显平滑偏差，尚无实测精度结论。

## 调用

将 [src](../src) 加入 Python 搜索路径后调用。支持非方形小块，图像次序与角度一一对应。

~~~python
from lunargs.matching import estimate

result = estimate(images, angles_deg, gsd_m, min_m=-3.0, max_m=3.0, step_m=0.1)
height_m = result["height_m"]
valid = result["valid"]
confidence = result["confidence"]
saturated = result["saturated"]
~~~

| 量 | 定义与检查 |
|---|---|
| images | V×H×W 灰度数组。输入前把无效哨兵值显式换成 NaN。不能传掩码数组、无穷或多通道颜色。 |
| angles_deg | 长度 V 的带符号角度，绝对值小于 90°。至少两个可用的不同角度。图像坐标向右为正，行号向下为正。 |
| gsd_m | 米／像素，正数。探测器坐标和输出地图在正视时具有相同采样间距和中心。 |
| min_m、max_m、step_m | 米。闭区间至少含两个完整步长。默认 61 层，步长决定代价采样，不代表有效分辨率或精度。 |
| height_m、valid | H×W 地图高程与布尔支持。无效处返回 NaN 和 False，不能把无效当平地。 |
| confidence | H×W，0 到 1，越大表示局部匹配可分性越好。没有概率标定。无效处与饱和处为 0。 |
| saturated | H×W，True 表示有效估计距离搜索端点不超过半步。保留高度和标记以便单列统计。 |

**实测接入条件**　影像必须已核准行对齐、像元中心、局部水平轴、参考高度面和观测角，并符合下述单轴正交模型。这里的裁块保持原视差。直接拿地理正射镶嵌图、未经几何处理的 NAC 推扫图或任意截取的不同中心小块输入都会破坏对应关系。实际相机需要先验证局部近似误差，残余行视差、太阳方向变化、阴影、遮挡和地形多解均需独立检查。若扩大测区，不能在同一套角度下任意平移裁块原点。需对各视图按新中心重投影，保留重叠区并检查拼接差异。

## 可复算的原理

### 投影与可辨性

输出列 j 的地图坐标为 x = g(j − c)，c = (W − 1)/2，g 为 GSD。高度向上为正。令 q = h/g，对相机 i 求影像列数

$$
u_i = c + (j-c+\delta)\cos a_i - q\sin a_i,\qquad v_i = \mathrm{row}.
$$

对各视图横坐标除去中心偏移和投影缩短后，两个观测之间的横向视差幅值为 $|q|\,|\tan a_i-\tan a_j|$。因此同样的子像元偏差在小角跨度下会放大。若右图采样额外用了 $u+\epsilon$，对称双视的高度误差约为 $g\epsilon/(2\sin a)$。这描述的是系统误差，即使匹配残差很小也可能存在。投影与[公共生成器的坐标约定](../src/lunargs/scene.py)一致，估计器独立实现投影，无生成器调用。

### 亮度、采样和代价

1. 各帧分别减中位数，再除以绝对中位差除以 0.67449 得到的尺度。对正的全局增益和加性偏置不敏感，假设各视图看见的亮度分布相近。以横纵二阶差分的绝对值中位数除以 $6\times0.67449$ 估计归一化噪声。白噪声经过可分离模板 [1,−2,1] 的双向作用，标准差放大 6 倍。真实纹理也会进入该估计。无有效模板、尺度为零或估计噪声 ≥0.95 的帧被丢弃。余下各帧噪声取下限 0.05，超过 max(2.5, 7 倍原噪声估计) 的局部中位偏差用 3×3 中位数修复。此门限可能误删真实尖锐结构。
2. 垂向高斯平滑 σ=0.55 px，半径 2，反射边界。横向分别用 δ=−0.25、+0.25 px 采样地图像元两侧，假设两侧同高。每个连续投影位置用归一化 σ=0.70 px 的六点高斯权，列号从 floor(u)−2 到 floor(u)+3。要求所有保留视图整个搜索范围内的插值列和垂向滤波足迹有效。对无效列的内部试算不输出。两侧平均的是代价。双采样的思路来自 [Szeliski 与 Scharstein，ECCV 2002，第 529–530 页](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/05/Szeliski-ECCV02.pdf#page=5)，这里的核和采样相位是本地选取。
3. 以 0.48 乘各保留帧噪声中位数近似两向平滑后的尺度，投影值除以此量得到 $f_i$。双视用均值作中心 μ，多视以中位数 m 初始化，按 $[1+((f_i-m)/2)^2]^{-1/2}$ 加权平均一次。每个高度标签计算
$$
C_p(q)=\tfrac12\sum_{\delta}\sum_i 4\left(\sqrt{1+((f_i-\mu)/2)^2}-1\right).
$$
大残差的惩罚转为近线性。没有显式遮挡模型，整幅错配或移动阴影仍可能支配代价。标签间代价极差 ≤10⁻¹⁰ 的像元无效，保留视角的正切值离均差平方和小于 10⁻¹² 则整块无效。

### 分裂求解与亚像元

令 D 为横纵相邻像元的前向差分，边界不跨出地图，$L=D^\top D$。设 q 为逐像元匹配高度，z 为平滑表面，两者均以 g 为单位。对有效数据项引入二次耦合，取

$$
\sum_p C_p(q_p)+\tfrac{\beta}2\lVert q-z\rVert^2
+\lambda_1\sum_e \kappa^2\left(\sqrt{1+(Dz)_e^2/\kappa^2}-1\right)
+\tfrac{\lambda_2}2\lVert Lz\rVert^2 .
$$

- 借鉴 [Newcombe 等，ICCV 2011，DTAM 式 7 和第 2.2 节](https://www.doc.ic.ac.uk/~ajd/Publications/newcombe_etal_iccv2011.pdf#page=3)的辅助变量分裂和离散匹配后细化。这里优化地图高度，采用余弦变换求解。稳健坡度项参考 [Brox 等，ECCV 2004，式 6–7](https://lmb.informatik.uni-freiburg.de/people/brox/pub/brox_eccv04_of.pdf#page=3) 的分段平滑思想，采用逐边惩罚。二阶拉普拉斯项、核和系数为本地设计。上述三份原文均于 2026-12-25 UTC 访问核对。实现独立编写，仅借鉴所列原理。
- 初值取空间 σ=1.5 px 的掩膜归一化代价最小值。每步先逐像元搜索 $C+\beta(q-z)^2/2$。离散极小值两侧的代价为 A、C₊，中心为 B，偏移为 $(A-C_+)/[2(A+C_+-2B)]$ 个标签，限于半步。端点或曲率不足时不外推。无观测位置在内部迭代取 q=z，仍受平滑耦合影响，最终保持无效。
- 取 $\kappa=0.12$，$W_{ee}=[1+((Dz)_e/\kappa)^2]^{-1/2}$。一阶惩罚对差分的二阶导数不超过 1，所以可用单位曲率构造上界。每次只更新一次表面
$$
(\beta I+\lambda_1L+\lambda_2L^2)z_{\rm next}
=\beta q+\lambda_1D^\top(I-W)Dz .
$$
  二维离散余弦变换将 L 对角化，各方向的特征值为 $2-2\cos(\pi k/N)$，相加即可。逆变换后裁到搜索区间。β 按几何序列从 0.03 到 12，共 18 步。最终 $(\lambda_1,\lambda_2)=(0.5,0.5)$。这是有限步近似，未证明收敛到全局最优。过度光滑会压低边缘和小地物的幅度。

### 置信度

令 B 为局部平均代价的最小值，G 为离初始高度至少 min(1, 0.4 × 搜索跨度) 个 g 的最优替代代价减 B，T 为视角正切值离均差平方和，V 为有效帧数。使用
$$
\frac{G}{G+0.1}\frac{T}{T+0.04}\frac1{1+|z-z_0|}\frac1{1+B/V}.
$$

该值同时惩罚歧义、弱几何、匹配与正则化解的偏离及大残差。稳定的错误对应也可能得高分。[配准反例](RESULTS.md#解析反例)展示了这个限制。跨不同照明和相机不保证可比。

## 运行

从项目仓库根目录用 PowerShell 7 运行。复算只读检查已提交记录，原始生成模式采用排他创建，避免覆盖原记录。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath '05_算法代码/src').Path
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider 05_算法代码/tests/test_matching.py 05_算法代码/tests/test_sweep.py
& $conda run --no-capture-output -n py312 python 05_算法代码/matching/development.py select --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/matching/development.py assess --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/matching/diagnostics.py --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/matching/review.py --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/matching/review.py --benchmark
~~~

[运行环境](../environments/cpu.txt)中仅算法需要 NumPy、SciPy。实测 Windows 11 x64、Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1，CPU 单线程，无 GPU。64×64、61 层，解析影像上下反射补至目标高度，预热 1 次后 5 次中位耗时约 81、160、268 ms（2、4、8 视）。另测 tracemalloc 峰值约 15.5、45.9、42.5 MiB，取决于标签分块，未覆盖进程全部内存。代价体内存仍随层数、高、宽的乘积增长，大图需另行设计分块。
