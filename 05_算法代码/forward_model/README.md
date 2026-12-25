# 坡度、采样密度与像元积分怎样改变几何估计

**优先验证投影面积权重。** 在这个一维正弦面上，加密地图节点仍可能留下系统偏差。归一化后，若每个节点只乘地图宽度，单位像面面积内仍会聚集过多或过少的样点。改用投影宽度能消除这一项。相邻节点的亮度解析积分还提供一种守恒且可微的对照，但在高频纹理上会产生插值平滑。[数值结果与反例](RESULTS.md)保留了它输给点泼溅的情况。

这是独立的一维前向模型试验，使用标定已知的正交双目、手工解析地形和固定亮度。测的是单个高度参数偏差，不涉及真实 NAC、完整三维高斯系统或完整 DEM 精度。所有公式和程序为本次独立推导与实现，未做首创性判断。

## 表面和体积需要区分的量

以正视格距为长度单位。地图高度 $z(x,y)$、投影 $u=cx-sz,\ v=y$，$c=\cos\theta,\ s=\sin\theta$，观察者从 +x 侧看时 $\theta>0$。记 $p=z_x,\ q=z_y$。局部映射及其投影面积比为

$$
A=\begin{pmatrix}c-sp&-sq\\0&1\end{pmatrix},\qquad J=\det A=c-sp.
$$

法向朝上的曲面微元大小为 $\sqrt{1+p^2+q^2}\,dx\,dy$。点乘朝向观测者的单位向量所给的余弦为 $J/\sqrt{1+p^2+q^2}$。两者相乘得 $J\,dx\,dy$。须已知单层可见、$J>0$，全局遮挡不能靠局部行列式判断。

1. **不透明地表。** 忽略传播衰减，单条射线携带命中处的辐亮度。均匀亮度的满覆盖区域不会因倾斜自动变暗。光照、出射角引起的反射变化需另行建模。对归一化探测器核 K，像元读数是 $\int K(u-u_0)L(u)\,du$。改用地图参数积分需乘 $J$，因为积分变量变了。它不是给每条射线额外乘一次余弦。离散点的面积应含原网格面积与 $J$。
2. **高斯足迹。** 对定义在地图参数域的高斯协方差 $\Sigma$，局部仿射投影得 $C=A\Sigma A^\top$。保持峰值时，未滤波二维高斯的总量由 $2\pi\sqrt{\det\Sigma}$ 变为 $2\pi J\sqrt{\det\Sigma}$。若再与单位积分光学高斯 P 卷积，协方差变成 $C+P$，峰值系数为 $\sqrt{\det C/\det(C+P)}$。若代码已经用未归一化、随投影改变宽度的峰值核，面积因子已进入核积分，不能盲目再乘 J。这里数值试验使用固定探测器核，另给采样点分配宽度。地图域协方差和表面正交切平面协方差也不能混用。
3. **光学厚度。** 体消光场 $\kappa$ 的射线厚度为 $\tau=\int\kappa\,dl$，透明率为 $e^{-\tau}$。正交投影时，$\int\tau\,du\,dv=\int\kappa\,dV$。固定消光总量的二维高斯厚度峰值与 $1/\sqrt{\det C}$ 成正比，薄层极限有 $1/J$ 因子。它对应固定质量的体模型。拿这种密度解释一个指定覆盖率的不透明表面会把斜率或节点数量混入亮度。即使强制厚度积分守恒，非线性不透明度 $1-e^{-\tau}$ 的积分也未必保持。

[AA-2DGS，Younes 与 Boukhayma，NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/0e29b70a7836581919add7f8f622dd2c-Abstract-Conference.html)的会议摘要讨论了物空间滤波与采样率。[Talegaonkar 等，CVPR 2025，第 3 节](https://openaccess.thecvf.com/content/CVPR2025/papers/Talegaonkar_Volumetrically_Consistent_3D_Gaussian_Rasterization_CVPR_2025_paper.pdf#page=3)给出了体透射与高斯光栅化近似的关系。两处于 2026-12-25 UTC 核对。这里关注这些因素对几何反演偏差的作用。

## 最小可微实现

[代码](sensor.py)只处理同一行上的单调可见剖面。对相邻投影节点 $a=u_j,b=u_{j+1}$，亮度在二者之间线性插值。标准差 $\sigma$ 的光学高斯叠加宽度 1 px 的矩形积分后，位于像元中心 d 的核为

$$
K(t)=\Phi((t+1/2)/\sigma)-\Phi((t-1/2)/\sigma),\quad t=u-d.
$$

设 $F(t)=\int_{-\infty}^t K(r)\,dr$ 和 $G(t)=\int_{-\infty}^t rK(r)\,dr$，$\Delta$ 表示函数在 $b-d$ 与 $a-d$ 两点之差。线段端点的权重为

$$
W_R=\frac{\Delta G-(a-d)\Delta F}{b-a},\qquad W_L=\Delta F-W_R.
$$

对亮度求导就是这两个权重。两者之和在相邻线段上望远镜相消，给出实际覆盖的核积分。未覆盖处按黑背景处理。节点高度导数也可直接给出。令 $m_j=(L_{j+1}-L_j)/(u_{j+1}-u_j)$，相邻段的移动边界项因亮度连续而抵消。内部节点有

$$
\partial_{z_j} I = s\left[m_{j-1}W_{R,j-1}+m_j W_{L,j}\right].
$$

边界还要计入与黑背景相接的跳变项。程序用标准正态 CDF 和 PDF 求矩，矩形核在离中心 $10\sigma+0.5$ px 外用饱和值。解析积分对**投影后的分段线性亮度**成立。改变网格会改变这幅插值图，故它仍有几何近似误差。

~~~python
from sensor import render

prediction, dI_dz, dI_dL = render(x, z, radiance, pixels, angle_deg=16., sigma=0.55)
~~~

x、z 及 radiance 是同长度节点向量。两张导数矩阵按像元和节点排列。若外部高度以米给出，输入前除以格距，返回的高度导数也需除以格距才能得到每米导数。严格要求投影递增，不处理折叠或多层互遮。

## 可辨性和系统误差

本实验估计 $z(x)=0.45x+a q(x)$ 的 a。双目共享亮度系数 $\beta$，观测向量为 y，成像设计矩阵 $B(a)$ 每景取 49 个像元、每行含 9 个基函数响应。对每个 a 先最小二乘消去亮度。记 $P_\perp=I-BB^+$，在真值处对误设前向模型的一阶近似为

$$
r=B\hat\beta-y,\quad g=P_\perp B_a\hat\beta,\qquad
\delta a\simeq -\frac{g^\top r}{g^\top g}.
$$

$B^+$ 是伪逆。这里用联合线性化消去亮度，近似忽略高阶项。若噪声为独立同方差高斯、模型局部准确且满秩，局部几何信息量为 $\|g\|^2/\sigma_n^2$。g 为零时没有一阶几何证据。沿 g 的成像误差才会在一阶推动估计值偏移，降低总体亮度残差不保证减小该偏移。评分脚本在拟合后使用已知真 a 做诊断，估计接口不接收真值。

- 正交双目中，重投影到共同横坐标 $\tilde u_i=u_i/\cos\theta_i$，视差为 $z(\tan\theta_2-\tan\theta_1)$。若是单目平面，未知亮度的正余弦配对可以直接变换相位吸收高度平移。[单元测试](test_sensor.py)用连续的高斯与矩形传递函数验证此事，避免插值误差造成假的可辨性。
- 对平行且已校准的针孔相机，焦距 f 以像元计，基线 B 与距离 Z 同单位，水平视差为 $f B/Z$。以逆深度 $\eta=1/Z$ 参数化，对应的导数为 $fB$，亮度约束还要乘图像梯度，并投影掉未知亮度和其他干扰项。基线为零、相位可被外观完全吸收或纹理沿极线恒定时，亮度守恒仍不能保证逆深度可辨。本实验没有把月面相对高程取倒数，未做透视实测。

## 遮挡的独立诊断

固定前景厚度 $\tau$，背景不透明。令 $f=F(u_e-d)$ 为左半面前景的滤波覆盖，$u_e$ 为边沿投影。真实前景系数是 $f(1-e^{-\tau})$，先混合厚度则为 $1-e^{-f\tau}$。因指数透射的非线性，后者在部分覆盖处更大。第二种误设进一步用 $\tau/J$ 代替 $\tau$。本例通过两个已知亮度层分离这些因素。两景相同的像素偏差只移动对称双目的横坐标，差分偏差才进入高度。实际地形有变光、未知材料和不对称遮挡，不能照搬此抵消。

## 复算

PowerShell 7 从项目根目录运行，脚本从本目录导入，无需安装。完整重放比较明细 CSV，容许绝对差 $10^{-7}$。省略 --verify 时仅允许新建不存在的记录。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider 05_算法代码/forward_model/test_sensor.py
& $conda run --no-capture-output -n py312 python 05_算法代码/forward_model/experiment.py --verify
& $conda run --no-capture-output -n py312 python 05_算法代码/forward_model/audit.py
& $conda run --no-capture-output -n py312 python 05_算法代码/forward_model/curvature.py
~~~
