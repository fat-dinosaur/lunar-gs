# 二维静光投影面积泼溅

**冻结复核未通过。** [一维剖面](../forward_model/README.md)上的投影宽度修正有明确的积分依据。进入二维含噪地形，固定迭代预算下，它的平均灰度残差略低于等权模型，几何误差没有一起下降。[结果与失败记录](RESULTS.md)列出共同支持、单端和配对误差、细分变化与开销。

## 接口

~~~python
from lunargs.conservative_splat import estimate

result = estimate(images, angles_deg, gsd_m, method="area", subdivision=2,
                  max_abs_m=3.0, increment_m=0.10)
height_m = result["height_m"]
~~~

[估计器](../src/lunargs/conservative_splat.py)接收当前栈的 V×H×W 有限线性灰度（0 到 1）、各景带符号正交角（度）、正视格距（米）及搜索参数。影像同中心、行对齐、静光且辐射一致，x 向右，y 沿行号增大，正角从 +x 侧观察。这里没有阴影、遮挡、变光、真实推扫相机或按景增益模型。切勿直接代入未对齐的条带。

| 字段 | 解释 |
|---|---|
| height_m、valid | 地图高程（米）和有效域。无效格置 NaN，不填零。 |
| confidence、saturated | 局部纹理分数（0 至 1）和距高度边界半个初始步长以内的标记。 |
| mode、folds | 成功时为算法名，失败时为原因。folds 统计有效候选区内水平投影顺序反转所触及的顶点数。 |
| iterations、evaluations | 优化器迭代和目标调用次数，不含初始匹配和最终残差读数。 |
| image_rmse、observations | 本算法观测域的灰度 RMSE 和残差项个数。前向与逆采样的观测域不同。 |

## 同一自由度下改变积分精度

令 $z=h/g$，高度 h 除以格距 g。两张未知二维地图为 z 和亮度 b，均为 H×W。使用 [matching.estimate](../src/lunargs/matching.py) 以 ±3 m 和 0.10 m 步长初始化 z，掩膜边缘在内部按最近有效值延拓。以相机初始投影的平滑观测均值初始化 b。没有已知坑位、干净亮度或形状先验。一个输入栈只有一对未知地图，拟合之间互不传递估计。

每格横纵各取 k 个等间隔中点，k 为 1、2 或 3。两个方向以线性插值矩阵 $X,Y$ 和水平导数矩阵 $D$ 表示。在格网节点处导数取左右平均，边界以常值延拓。分点高度为 $Z=YzX^\top$，分点亮度为 $B=YbX^\top$，水平坡度为 $p=YzD^\top$。k 从 1 到 3 时，64×64 地图的积分点数从 4096 增至 36864，未知量始终是 8192 个。

对相机 $c=\cos\theta,\ s=\sin\theta$，像面列中心为 $c_x=(W-1)/2$。地图样点横坐标 x 为以格距计的列号，投影为 $u=c_x+c(x-c_x)-sZ,\ v=y$。二维面积雅可比为

$$
J=\det\begin{pmatrix}c-sp&-s Z_y\\0&1\end{pmatrix}=c-sp .
$$

高度和亮度都随 x、y 变化。推导只在单层可见且投影单调时成立。J 表示地图面积到像面面积的变换，不能直接当作月壤反射律。两个前向方法用完全相同的二维探测器高斯核，标准差 0.71 px，近似光学模糊与像元积分的联合二阶矩。横向取 floor(u)−3 至 floor(u)+4 的八列，纵向按全部行作可分离积。定义

$$
w_{di}=K(d-u_i,v_d-v_i)m_i,\qquad
\hat I_d=\frac{\sum_i w_{di} B_i}{10^{-15}+\sum_i w_{di}} .
$$

- unit 取 $m_i=1/k^2$，area 取 $m_i=\max(J_i,0.05)/k^2$ 以保护迭代中的小分母。两者都对总权重归一化。均匀亮度在有充分支持的区域保持不变。
- 单个权重对预测值的导数为 $(B_i-\hat I_d)/(10^{-15}+\sum w)$。高度经中心移动和面积变化两条路径进入。若分点的列坐标、质量导数分别为 $G_u,G_m$，投影项对原网格的梯度为 $-sY^\top(G_u X+(G_m\mathbf{1}_{J>0.05})D/k^2)$，等权版略去第二项。横向八点邻域固定时该表达式精确，跨越整数列时有极小的截断尾差。
- stereo 是无前向泼溅的逆采样对照。先纵向平滑 σ=0.50 px，再从投影列横向用 σ=0.71 px 的归一化八点高斯取样，与原格 b 比较。k 对它不起作用。其残差受插值和滤波影响，不能用它的原生 RMSE 与前向模型直接排名。

三个方法均把观测残差平方和乘 $1/(2\cdot0.015^2)$，用相同先验

$$
0.7\sum_{\mathrm{edges}}(\Delta z)^2+
50\sum_{\mathrm{edges}}(\Delta b)^2+
50\sum_{\theta,x,y}\left[\max(0,0.15-c+s\Delta_x z)\right]^2 .
$$

最后项抑制水平折叠。使用可逆余弦变换预条件、高度 tanh 限界、亮度区间 [0,1]，L-BFGS-B 最多 60 步。未做二阶曲率、特征匹配约束、初值保真项或额外光照建模。

## 有限视野与可靠度

观测域固定，去掉上下各 2 行，限制传感器中心相对列距离不超过 $c_x c-|s|z_\mathrm{max}-2$，其中 $z_\mathrm{max}=h_\mathrm{max}/g$。地图只报告在搜索两端投影仍落在各相机该窗口内、初始匹配有效且无折叠的格点。使用安全边缘和归一化的尾部近似，不代表整个高斯核有严格有限支持。±16°、±4° 两组分别只有 3120、3360 个共同地图像元，对应全部 4096 格的 76.17%、82.03%。前向观测数分别为 6480、6960，逆采样为 6240、6720。

纹理分数基于 $\sum_i(\tan\theta_i-\overline{\tan\theta})^2$ 乘横向亮度梯度的局部均方，再除以 $0.015^2$。梯度前将 b 用 σ=0.71 px 平滑，平方后用 σ=1.5 px 聚合，最后以 $r/(1+r)$ 限幅，在无效或饱和处置零。它不能识别系统误差、孔径歧义或正则引入的偏差，未经概率标定。实测的四分位顺序反例见[报告](RESULTS.md)。

## 核验方式

从工作树根目录用 PowerShell 7 和 py312 运行。以下命令不重拟合开发地形。审计检查源码 SHA-256（文本换行归一为 LF）、单端差、配对响应、共同支持数、聚合量及冻结判据。记录仅保存轻量统计，不能由统计重建像元数组。若独立重算，可在不含原 JSON 记录的单独源码副本中执行 [development.py](development.py) select 再 check，脚本按排他模式创建文件。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Resolve-Path -LiteralPath '05_算法代码/src').Path
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider 05_算法代码/tests/test_pyramid_conservative_splat.py
& $conda run --no-capture-output -n py312 python 05_算法代码/conservative_splat/audit.py select
& $conda run --no-capture-output -n py312 python 05_算法代码/conservative_splat/audit.py check
~~~
