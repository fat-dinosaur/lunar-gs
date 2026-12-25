# E012 单视行的三维椭球泼溅

**结论限于合成开发例。** 一条只接收中心行的理想相机看见沿行同色的单值地表。地表正排抬升时，物理亮度导数为 0。相同采样几何下，独立实现的中心有序椭球模型导数为 **+0.04887515**。实数区间证书确认主例没有换序、图块进出或透明度门限切换。改变色阶后，两种模型的导数还能反号。

[预登记](plan.json) `d1c07cd`，最小[渲染接口](ordered.py) `46daf5a`。参考主树 `03_参考文献/显式泼溅复核`。本目录实现纯 PyTorch 前向与自动微分，并另写解析方向导数。未编译、导入或执行任何官方光栅器，未跑训练、反演或实景。不能用此处结果指认官方反传错误、证明地形恢复误差或估计真实月面偏差。

## 一次独立交叉核验

```python
import sys
import torch
sys.path.insert(0, "05_算法代码/ordered_splats")
import ordered

data = ordered.scene()
out = ordered.render(data, pixel=(32, 32))
channel = out["C"][0]
gradient, = torch.autograd.grad(channel, data["means3D"])
print(channel.item(), gradient[:41, 2].sum().item(), out["active"].tolist())
```

`scene` 接收 `delta`、`s`、`H`、`phase`、`sigma`、`same`、`common`、`bg`、`opacity`、`aa`、`dtype`、`device`。`render` 输出线性 RGB `C`、剩余透射率 `T`、覆盖 `A=1−T`、去掉背景后按覆盖归一的 `N`。零覆盖时 `N` 未定义，返回 NaN。`ids` 是全部中心的排序，`present` 是像素图块候选掩膜，`active` 才是实际贡献的零基原始索引。`row(data)` 求中心行 65 个 RGB。默认让世界中心参与微分，`colors`、`covariance` 可独立开启梯度。数据范围以预案的小规模正定协方差、正不透明度场景为限。

正排在前，负排在后，每排 41 个中心，$x=0.5j+0.17$，$j=-20,\ldots,20$。$(y,z)$ 分别为 $(0.5,0.37+\delta)$、$(-0.5,0)$，常色 0.9、0.2，三通道相同。世界标准差 $(1.15,0.95,0.15)$，各核峰值不透明度为 0.18，背景 0.05。长度为任意一致单位。

相机中心 $(-sH,0,H)$，$s=0.75$，$H=30$，记 $r=\sqrt{1+s^2}$，$U=1/r$，$V=s/r$。焦距 $f=Hr^2=46.875$ px。世界到相机的三个分量为

$$
X=Ux+Vz,\qquad Y=y,\qquad D=rH+Vx-Uz.
$$

$D$ 正向朝前，$Y$ 正向沿行号增长，保留参考协议的手性，视图线性块行列式为 −1。不要直接把该块当成旋转四元数。改为右手相机需同时反射相机 Y 和行索引。图幅 65×65，(列,行) 整数为像元中心。参考实现的中心投影为 $(32,32)+f(X,Y)/(D+10^{-7})$，投影雅可比则用 $D$。物理狭缝几何不加该稳定项。

### 交给独立环境的参数

- `official_inputs(data)` 返回 `settings`、`inputs` 两组命名参数，供外部 GraphDeco `GaussianRasterizationSettings` 和 `GaussianRasterizer.forward`。选择 GPU 时用 `scene(dtype=torch.float32,device="cuda")`。传入视图矩阵 $W^\top$、完整矩阵 $(PW)^\top$ 的连续存储，投影的齐次分母为视图深度。世界协方差按 xx、xy、xz、yy、yz、zz 展开，使用 `cov3D_precomp`、`colors_precomp`，球谐关闭。第二入口 `axes=True` 仅接受对角协方差，给出标准差与单位 wxyz 四元数。输出参照原始 RGB 的 `[0,32,32]`。`means2D` 仅作原版参数占位，三维方向梯度取 `means3D`。
- `gsplat_inputs(data)` 返回 `rasterization` 参数。$W$ 不转置，内参主点取 $(32.5,32.5)$，矩阵协方差按原始 3×3 传入。可同样选择 `axes=True`。线性颜色参照 `[0,32,32,0]`。近面 0.2、低通 0.3、图块 16，默认 classic。相机、颜色和三维核等价不保证各后端的边界或反传相同。
- [接口核验](checks.py)分别从两组导出矩阵重新计算像点，检查半像素偏移、连续存储与尺度路径。未执行外部库的渲染调用。单精度的两种矩阵换算误差峰值均为 $3.82\times10^{-6}$ px 以内。若外部仅返回 RGB，在背景取 1、0 时的输出差为 $T$，背景 .05 时应满足 $C_{.05}=C_0+.05T$。禁用曝光及额外颜色变换。

## 参考位置和差异

核对 [Kerbl 等 2023，式 3–6、§6、附录 C](https://3dvar.com/Kerbl20233D.pdf#page=6)，以及下表的固定版本。下表标记采用 GitHub 文件行号。

|路径|复核内容|
|---|---|
|[auxiliary.h 的像素、图块和矩阵](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/auxiliary.h#L38-L92) 与[近面](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/auxiliary.h#L151-L169)|近面要求 $D>0.2$。图块上下界先按 16 取整再夹到网格，右端开。|
|[forward.cu 投影](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu#L67-L108)与[预处理](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu#L178-L265)|切向比限制在各方向视场半角正切的 1.3 倍，作用在雅可比。$S=J\Sigma J^\top$，$M=S+0.3I$。打开 AA 才另乘 $\sqrt{\max(0.000025,\det S/\det M)}$。|
|[图块规格](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/config.h#L14-L20)、[中心键](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/rasterizer_impl.cu#L90-L109)、[排序](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/rasterizer_impl.cu#L282-L337)|半径取 $\lceil3\sqrt{m+\sqrt{\max(0.1,m^2-\det M)}}\rceil$，$m=\operatorname{tr}(M)/2$。该半径只决定候选图块，不额外作像素三倍半径硬截断。|
|[像素循环](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu#L320-L392)与[反传](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/backward.cu#L536-L635)|核权先乘不透明度和 AA 因子，截顶 0.99，低于 1/255 不入列。若加入某项将使 $T<10^{-4}$，该项及后续均不加入。|
|[投影协方差的反向处理](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/backward.cu#L208-L325)与[接口](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/diff_gaussian_rasterization/__init__.py#L130-L212)|原版有手写反传与求逆稳定项。独立程序自动微分本身的实际前向，截顶、边界与浮点实现不保证同梯度。|
|[gsplat v1.5.3 接口](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py#L20-L85)、[协方差](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py#L250-L290)与[像元中心](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu#L50-L80)|显式传预计算颜色和协方差。gsplat 的像素取整数加 0.5，核验应配套转换主点。|

本实现按像素在全表作稳定深度排序，再把不可见项的权重置零，等价于保留相同次序的局部候选。原程序使用并行图块列表和深度键，两者同深时的先后、投影算术、乘积次序及浮点舍入均需另核。这里没有原子加法、训练损失、球谐、深度输出或曝光。单精度 CUDA 仅运行 PyTorch 运算。

## 固定分支和方向梯度

[解析对照](differential.py)在不调用反向传播的情况下，用 $w=M^{-1}(\mu-p)$ 得到

$$
(\log G)'=-\mu'^\top w+\tfrac12 w^\top M'w,\qquad
S'=J'\Sigma J^\top+J\Sigma'J^\top+J\Sigma J'^\top .
$$

额外 AA 因子在未触底时的对数导数为 $\tfrac12\operatorname{tr}(S^{-1}S'-M^{-1}M')$。保留项进入前到后合成，$T_i$ 是其前方透射率，$B_i$ 是移除本项及此前项后剩余的带背景颜色。令 $A=1-T$，$N=(C-Tc_b)/A$，背景 $c_b$ 不动，

$$
C'=\sum_i T_i[\alpha'_i(c_i-B_i)+\alpha_i c'_i],\quad
A'=T\sum_i\frac{\alpha'_i}{1-\alpha_i},\quad
N'=\frac{C'+(c_b-N)A'}A .
$$

中心键严格分离时，排序这个离散置换在局部固定。以下主例中，直接项为 $\sum T_i\alpha'_ic_i$，透射项为 $-\sum T_i\alpha'_i B_i$。正排抬升方向如下。

|来源|直接项|透射项|合计 dC|dA|
|---|---:|---:|---:|---:|
|像点|+0.126996329|−0.081314287|+0.045682042|−0.001882224|
|屏幕协方差|+0.006250913|−0.003057808|+0.003193105|+0.001504316|
|合计|+0.133247242|−0.084372095|+0.048875147|−0.000377909|

**严格区间。** 两排键分别为 $37.5+0.6x-0.8(0.37+\delta)$ 与 $37.5+0.6x$。相邻异排最近相等事件为 $\delta=-0.37,\ 0.005$，开区间内中心排序严格不变。这一结论只覆盖排序。[有理数证书](certificate.py)独立在 $[-1/250,1/250]$ 同时包络中心投影、视场夹紧、半径、图块与门限。用指数级数正项余量界验证 $e^{3.82}<255\times0.18<e^{3.83}$，所有半二次型区间均在这段之外。82 个中心中 57 个覆盖目标图块，28 项参与像素。即使每项达到 0.18，末透射率仍不小于 $0.82^{28}>0.00386$。[证书结果](certificate.json)核对了 CPU 的有效 ID 列表。证书限于预登记的实数公式，不包络硬件舍入及其他配置。

### [CPU 双精度结果](cpu.json)

主例 $C=0.530346483$，$A=0.886415981$，$N=0.591897364$，$N'=0.055368964$。无图块且齐次分母不加稳定项时，与先前 `ell-gate` 的输出和导数按九位小数一致。两档差分 $10^{-5},2.5\times10^{-6}$ 在主例上对三个输出的最大绝对误差分别约 $1.22\times10^{-11},5.08\times10^{-11}$。中心差商步长 0.006 与 0.01 已过换序点，亮度差商 2.72479 和 1.65317，不能解释为局部导数。

|单项改动|参与数|dC|解释|
|---|---:|---:|---|
|原方向|28|+0.048875|正排 z 抬升|
|反转次序|28|−0.050426|固定权重函数，仅置换列表|
|水平面中心射线交点键|28|−0.000843|人为采用另一种键，非体核的精确深度|
|去除低通|25|+0.046445|同时改变有效集合|
|额外 AA|27|+0.038590|其中行列式补偿贡献 +0.001365|
|缩核 / 放大|14 / 44|+0.016502 / +0.052203|标准差各为 (.4,.35,.15) / (1.9,1.4,.15)|
|两排共同抬升|28|+0.000461|保留透视和门限|
|所有核颜色均为 0.9|28|−0.000321|仅有覆盖变化，dN 为零|
|天底|26|−0.002063|同排键持续并列，稳定排序，非严格分离例|
|正排材质增加一个单位|28|+0.496263|固定几何，按亮度单位求导|
|中心各沿自身视线移远|28|−0.140419|对相对射程变化率求导，协方差不变|
|同上并同比例放大核|28|约 −4.65×10⁻¹⁰|协方差切向量为 $2\Sigma$。去掉 $10^{-7}$ 后接近机器零|

16 个离散相位、斜视正负号、中心与水平键共 64 组，两个差分步长的端点均未检出事件，三项输出的最大差分误差小于 $1.21\times10^{-10}$。中心键 dC 在 +0.046697 至 +0.049145，水平键在 −0.003412 至 −0.000393。相位扫描没有逐组全区间证书，也不构成独立试验重复。

## 单值地表的修正及反例

[对照](sheet.py)使用一个已知的规则地表。沿行同色时真实理想狭缝像元只接收 $y=0$ 的光，中心高度 $h=(0.37+\delta)/2$，出射亮度 0.55 固定。加上沿 x 的材质边界时，用
$p(x,h)=f(x+sh)/(f+sx-h)$
算边界位置，在 $[-0.5,0.5]$ 上对受光长度积分。本例只取单个时刻，区别于九次平移曝光平均。另一个有限竖向角宽例在平面上取 $c(y)=0.4+0.3y^2$，即使无沿行纹理，物理 dC 也有 −0.001067。

比较三种针对已知单值表面的做法。先去掉前后遮挡，把保留的核当作同面样本，按 α 加权归一。再乘水平采样单元投影面积与归一化核质量因子 $f^2(H-z)/(D^3\sqrt{\det M})$。各排切平面水平且地面单元大小相同，常值因子可约去。最后让各排独立归一，再按目标扫描线等权插值。另设几何参照，将两排高度和材质插值到中线，按相邻 x 的中点构造等宽单元，按其投影边界与像元的交叠长度求和。后者需要已知的规则拓扑与单调投影。

|场景 dC|物理积分|原排序|同面 α 归一|再乘面积|再分排|投影单元|
|---|---:|---:|---:|---:|---:|---:|
|无沿行纹理|0|+0.048875|−0.000476|+0.001536|0|0|
|x>0 加 0.1，相位 .25|−0.037798|+0.041033|−0.012129|−0.010129|−0.011289|−0.037798|
|同阶跃，相位 .17|−0.037798|+0.040844|−0.011894|−0.009905|−0.011413|−0.037760|
|x 在 (.31,.43) 加 0.1，相位 .25|−0.037940|+0.048538|−0.000829|+0.001187|0|0|

- 面积权单独使用在首例反而增大绝对残余。分排归一能保持各排常数，但抹宽材质边界。相位 .25 的阶跃恰好在单元分界，单元积分才精确恢复该例。窄亮条没有落在任何采样中心上，两种方案都漏掉了真实变化。
- 两个独立前后层沿中心射线相互越过，峰值 α 均为 .95，颜色为 .9 与 .2。真实不透明首交亮度跳 0.7，前后合成跳 $0.95^2\times0.7=0.63175$。强行当作同一表面归一则前后均为 0.55。这一反例要求先有可靠的邻域与遮挡分层依据。真实分层判别、未知材质和不规则地表的鲁棒修正均未解决。

## [CPU 与 GPU 对照](cuda.json)

首次 CPU 使用 py312 的 PyTorch 2.2.2。随后在同一只读覆盖环境的 PyTorch 2.5.1+cu124 中分别运行 FP32 CPU 和 NVIDIA GeForce RTX 4060 Laptop GPU。禁用矩阵乘法 TF32，单 CPU 线程。PyTorch CUDA 分配器峰值使用 17,205,248 B，预留 22 MiB，限制为 192 MiB 以内。该计数不含 CUDA 驱动上下文。

- 主例、AA、共同抬升、天底和窄核五组同配置的离散轨迹摘要在两端一致。三项输出及三个方向导数的最大绝对差 $1.20\times10^{-7}$ 以内。中心行 65 个红通道值和三背景线性闭合的最大差各在 $5.97\times10^{-8}$ 以内。重复前向、反向的主例三个值及导数在各自环境内一致。
- GPU 主例 C=0.53034651，dC=0.04887521。步长 0.004、0.002、0.001、0.0005 的亮度中心差商为 0.0488609、0.0488907、0.0488460、0.0488162。小步长出现单精度消减，不用最小步长作精确导数判定。步长 0.006 已越过事件，约 2.72479。
- 这些对照只覆盖同一套 PyTorch 公式在两种设备上的执行。独立官方扩展测试应另存编译环境、提交、颜色、三维梯度和同分支证据。

## 本机重放

从项目根目录执行。两个 `checks.py` 调用默认只读已登记结果，检查同机数值和源码摘要，排除分配器峰值。仅 `--record` 会重新写入。不同库版本或平台可能无法逐值重放。GPU 命令放入单独 PowerShell 进程，`PYTHONPATH` 指向已核验覆盖根。无需安装、编译或联网。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '05_算法代码/ordered_splats'
& $conda run --no-capture-output -n py312 python -B "$d/checks.py"
& $conda run --no-capture-output -n py312 python -B "$d/certificate.py"
```

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:PYTHONPATH = 'E:\毕业设计\lunar-gs\local\runtime\verified-gpu'
$env:CUDA_CACHE_DISABLE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $conda run --no-capture-output -n py312 python -B '05_算法代码/ordered_splats/checks.py' --cuda
```
