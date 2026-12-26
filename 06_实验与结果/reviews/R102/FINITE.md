# R102 · 全实轴限幅模型的五组有限窗证书

固定 $B=\pi/2$，令 $q=3-2\sqrt2$，$T=\pi(1-q^2)/\sqrt q$。采用 [PROFILES](PROFILES.md) 的样本商空间记号，一个向量 $d$ 对应 $g(n)=(-1)^{n-1}Rq^R d_n$，$1\le n\le R$。$g$ 为实奇函数，分布谱支撑在闭带 $[-B,B]$，其范数取整条实轴的上确界。记 $T_R=1/\|S_R(\mathbf1)\|$、$t_R=1/\sup_{\|d\|_\infty\le1}\|S_R(d)\|$。下文误差和角频率以格点为单位。见[预登记](FINITE_PLAN.md)。

## 已核结论

在下表五个半窗，$t_R=T_R>T$，且 $\|d\|_\infty\le1$ 时，恰有 $d=\pm\mathbf1$ 达到最大商范数。给出的唯一性只涉及样本数据。每个窗口的充分判据都是最后一列严格小于 1。所有数值均为向外取整的上下限。

| $R$ | $t_R=T_R$ | $t_R/T$ | $R^{1/3}(t_R/T-1)$ | $\eta$ 上界 |
|---:|---:|---:|---:|---:|
| 4 | [8.141511038, 8.146553029] | [1.106001814, 1.106686756] | [0.168267392, 0.169354668] | 0.683112319 |
| 8 | [8.219981038, 8.234792044] | [1.116661747, 1.118673782] | [0.233323495, 0.237347564] | 0.907434596 |
| 16 | [8.123104869, 8.159508486] | [1.103501387, 1.108446719] | [0.260807153, 0.273268606] | 0.582045623 |
| 32 | [7.966731077, 8.053613274] | [1.082258439, 1.094061146] | [0.261154265, 0.298625524] | 0.668228422 |
| 64 | [7.776765735, 8.007018525] | [1.056452171, 1.087731378] | [0.225808685, 0.350925511] | 0.797921298 |

在这五点中，补偿量的区间能严格分出 $4<8<16$ 三点的升序。16、32、64 三点的补偿区间有重叠。原半径从 4 到 8 增大，从 8 到 16、16 到 32 减小。不能按这张表外推余下窗口的单调性、渐近常数或所有有限窗的精确等号。这里对固定半带宽作有限维与无穷维配对，不依赖大窗谐波估计、Airy 转折层、真实地形或任何仪器读数。

## 复算入口

[核验器](finite_check.py) 只用 Python 标准库的整数与有理数，不导入[候选搜索程序](finite_search.py)。在本目录以 PowerShell 7 执行，断言保持开启。第一组应逐行一致于 [finite_bounds.jsonl](finite_bounds.jsonl)，第二组应逐行一致于 [finite_first.jsonl](finite_first.jsonl)。两组共 13 行，本次按此范围重算。Git 可能规范化文本换行符。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B finite_check.py finite_witness.json
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B finite_check.py finite_first.json
~~~

主表的[整数见证](finite_witness.json)按 $R$ 升序。字段 $M,N,U,K$ 为下文的网格与尾段参数。字段 **lo**、**aux** 是正弦系数的整数分子，分母 $Q=10^{16}$。**lam** 和 **pts** 第二坐标是对偶乘子，按整数直接用即可，因为整个比值齐次。**pts** 第一坐标为正实轴位置的分子，分母 $K$。**last_w** 切换到最后一行 $W$ 坐标分配权。输出字段 **radii_equal_certified** 和 **unique_patterns_certified** 只报告充分条件是否通过，未通过不代表命题为假。

如要重做候选搜索，运行以下两行。搜索使用 NumPy、SciPy 和 mpmath，线性规划传给 HiGHS 的线程数为 1。搜索的峰位和取整随依赖、舍入可能变化，需再次执行核验。给定见证的复核不需要重新搜索。

~~~powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B finite_search.py --out candidate.json
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B finite_check.py candidate.json
~~~

## 1　精确补矩与样本方向

### 1.1　已知样本到正交坐标

令 $F_{jn}$ 为 $\sin v\,\mathcal T_j(1+2\cos v)$ 的第 $n$ 个正弦系数，$0\le j<R$。写 $v=\pi-\xi$，于是 [baseline](../../../01_基础知识/sampling_manuscript/baseline.tex) 的低阶矩为
\[
 u_j=\sum_n(-1)^{j+n-1}F_{jn}g(n),\qquad
 u_j(S_R(d))=(-1)^j Rq^R \sum_n F_{jn}d_n .
\]
核验器 **matrix** 用 $z=e^{iv}$ 对 $\mathcal T_j(1+z+z^{-1})$ 作整数 Laurent 递推，乘 $z-z^{-1}$ 后的正次数系数恰为 $F_{jn}$。这是整三角矩阵的无舍入计算。

记 $W_i=1+2\sum_{j=1}^i\mathcal T_j$，$\gamma_i=u_0+2\sum_{j=1}^i u_j$。由 [precision 的半整数坐标](../../../01_基础知识/sampling_manuscript/precision.tex)，对 $b=h=1/\sqrt2$，有实奇限带场
\[
 g_i(x)=\frac1{\pi b}\int_0^\pi
       \sin(x\omega(\theta))\frac{\sin((i+1/2)\theta)}
                     {\sqrt{1-b^2\sin^2(\theta/2)}}\,d\theta .
\]
因 $\sin\omega\,W_j(\cos\theta)=2b\sqrt{1-b^2\sin^2(\theta/2)}\sin((j+1/2)\theta)$，正交性给 $\gamma_j(g_i)=\mathbf1_{i=j}$。又因积分 $\int_0^\pi|\sin((i+1/2)\theta)|\,d\theta=2$，有 $\|g_i\|_\infty\le2/(\pi b h)=4/\pi$。此处采用未反射的简单函数。

若一个周期见证只近似达到低阶目标矩，令 $\Delta\gamma_i$ 为目标减见证所对应的坐标差，加入 $\sum_{i<R}\Delta\gamma_i g_i$ 即得到全部**精确样本**，实轴范数额外代价至多 $(4/\pi)\sum_i|\Delta\gamma_i|$。主见证的这一代价见 **repair_norm_hi**。在 $R=16,32,64$，辅助见证要达到的目标为 $u_{R-2}=1/2,u_{R-1}=-1/2$，其余低阶矩为零，即 $\gamma=e_{R-2}$。对它仍以原 $4/\pi$ 做补矩，再将所得场的严格范数上界用作 $g_{R-2}$ 的成本。不存在循环调用。记这些逐坐标成本为 $c_i$，辅助见证未提供时全取 $4/\pi$。

### 1.2　用一组额外坐标控制全部立方体

写
\[
 D_{in}=F_{0n}+2\sum_{j=1}^i(-1)^jF_{jn},
 \quad H_i=\sum_n D_{in},\quad w_n=\frac{D_{R-1,n}}{H_{R-1}} .
\]
主表中以整数验证 $(-1)^{R-1}D_{R-1,n}>0$，所以 $w_n>0$ 且 $\sum w_n=1$。早期见证另用 $w_n=F_{R-1,n}/\sum F_{R-1,n}$。令
\[
 E_n=Rq^R\sum_{i=0}^{R-1}c_i|D_{in}-w_n H_i| .
\]
则 $\|S_R(e_n)-w_n S_R(\mathbf1)\|\le E_n$，由上节逐坐标插值立即成立。

给定 $\|d\|_\infty\le1$，整体变号使 $\alpha=w\cdot d\ge0$。由于列修正之和为零，
\[
 \|S_R(d)\|\le \alpha\|S_R(\mathbf1)\|+\sum_n(1-d_n)E_n .
 \tag{1}
\]
若已有纯交替的见证范数上界 $P$，则 $T_R\ge1/P$，且
\[
 t_R\ge [P+2\sum_n(E_n-w_nP)_+]^{-1}.
\]
代码用同一个有理上界 $P$ 在前式两处代入，理由是先用 $\alpha P$ 再精确改写为 $P+\sum(1-d_n)(E_n-w_nP)$，之后才取正部。**all_data_cost_hi** 为括号中额外项。

另取下文的半径上界 $T_R\le U_*$，定义 $\eta=U_*\max_n(E_n/w_n)$。注意这里用的是半径上界，直接把 $P$ 当成 $1/T_R$ 不能证明半径相等。由 (1)，还原任意整体符号后，
\[
 T_R\|S_R(d)\|\le |w\cdot d|+\eta(1-|w\cdot d|).
 \tag{2}
\]
只要 $\eta\le1$ 即有 $t_R=T_R$。若 $\eta<1$，取等号只能有 $|w\cdot d|=1$，即全正或全负。进一步，对任意单位支撑泛函 $\ell$，若 $\ell S_R(\mathbf1)=1/T_R$，则
\[
 (1-\eta)w_n\le T_R\ell S_R(e_n)\le(1+\eta)w_n .
\]
因此每个这样的法向在交替化后各坐标都严格为正。主表给出 $\eta$ 的上界，已计入所有余项。

## 2　半径下界的整条实轴核验

### 2.1　整数常量与三角函数

令 $S=2^{448}$，有理数均用整数分子分母或固定尺度向外取整。核验器的 **fixed_pi** 用 $\pi=16\arctan(1/5)-4\arctan(1/239)$，各取 128 项，单项绝对值乘 $S$ 后下取整。按交错尾项界，每个尾项乘 $S$ 后小于 1，故总误差小于 $2600/S$。记 $|p-S\pi|\le e_p=2600$。$\sqrt2$ 由 $\lfloor\sqrt{2S^2}\rfloor$ 和相邻整数夹逼。由 $q=3-2\sqrt2$ 两端分别逐次下取整和上取整，得到 $q^R\in[q_l/S,q_u/S]$。另用 $\sqrt q=\sqrt2-1$ 直接夹住 $T$。$R^{1/3}$ 在尺度 $S$ 上用整数二分，乘可能为负的差值时交换端点。

对二次幂 $m$，函数 **cosines** 先以半角公式取 $c=\cos(\pi/(2m))$ 的近似。每步为 $\lfloor\sqrt{\lfloor(S+C)S/2\rfloor}\rfloor$，$C$ 是上一步整数近似。这与对精确被开方数开根后再下取整相同。半角映射在 $[0,1]$ 上导数小于 $1/2$，故 $c$ 的误差小于 $2/S$。逐次以第一类切比雪夫递推生成第一象限，改变自变量的代价至多 $2m^2/S$，因 $|\mathcal T_i'|\le i^2$。每步额外取整误差至多 $1/S$，到第 $i$ 步受第二类多项式上界 $|U_j|\le j+1$ 传播，合计小于 $m^2/S$。反射得到一个周期的余弦表，逐值误差以 $e_c/S=4m^2/S$ 统一覆盖。

### 2.2　整数 Fourier 变换与实轴间隙

主见证为
\[
 f(x)=Q^{-1}\sum_{j=1}^M a_j\sin(j\pi x/(2M)),
\]
其中 $a_j$ 是 **lo** 数组。这是周期 $4M$ 的全域带限场。**grid_max** 对长度 $n=4MK$、系数 $[0,a_1,\ldots,a_M,0,\ldots]$ 作正号整数快速 Fourier 变换，虚部给出 $Qf(l/K)$ 的近似。根表由 $m=MK$ 的余弦表降到 $P_0=2^{100}$ 取整，每个实部或虚部的误差至多 $\varepsilon/P_0$，$\varepsilon=\lceil e_c P_0/S\rceil+1$。

设 $A=\sum|a_j|$，$\delta=2\varepsilon/P_0$。一次复乘产生的根误差至多 $\delta$ 乘真实子变换模，两个分量的取整合计模小于 2。已有的子树误差最多按 $1+\delta$ 放大，再加另一个子树误差。对任一输出坐标逐层看，同层所有被调用的子树真值模之和至多 $A$，因输入指标集不交。共有至多 $n-1$ 个合并节点，且代码检查 $n\varepsilon<P_0/4$，故 $(1+\delta)^{\log_2 n}<2$。误差预算取
\[
 4n+\left\lceil4\varepsilon\,{\rm bitlength}(n)\,A/P_0\right\rceil .
\]
这是整数系数尺度，加入最大绝对虚部后才除以 $Q$。

还需支付连续实轴的间隙。这里 $\|f''\|_\infty\le B^2\|f\|_\infty$ 可直接从 $\xi^2$ 在 $[-B,B]$ 的余弦级数证明。常数为 $B^2/3$，第 $k\ge1$ 项系数为 $4B^2(-1)^k/(\pi^2 k^2)$，在 $\xi=B$ 全部同号，绝对和为 $B^2$。作用于有限频谱时各余弦乘子只是两次平移的均值。一个峰距最近网点至多 $1/(2K)$，在那里用二阶 Taylor 界，故实轴范数至多取整后网格上界除以 $1-\pi^2/(32K^2)$。分母使用 $\pi$ 的上端。辅助见证同理，但 $M$ 取 **aux** 的长度、$K=32$。

### 2.3　低阶目标的补偿精度

核验器 **repair** 采用 $m=M$ 的完整余弦表，利用 $\sin t=\cos(\pi/2-t)$ 计算正半窗样本。以 $S$ 为单位，每个样本误差至多 $1+\lceil e_c A/Q\rceil$。主目标先取 $(-1)^{n-1}R q_l$，再加 $R(q_u-q_l)$ 的不确定度。辅助情形直接在低阶矩中加入 $\pm S/2$，没有目标样本不确定度。对每一行用绝对系数和传播样本误差，在累积 $\gamma_i$ 时继续保留误差，再取绝对值上界。以 $\pi$ 下端给 $4/\pi$ 上界，按第 1.1 节把这部分总代价加到周期峰值上。由此得到 $P$ 及 $T_R$ 的严格下界 $1/P$。输入精度有限也不要求奇小样本恰好能由浮点数表示。

## 3　半径上界的全闭带核验

### 3.1　所有奇带限函数的奇格恒等式

令 $\ell=2j+1>0$。当 $t>0$ 不是正奇整数时，有
\[
 g(t)=\sum_{\ell>0,\ \ell\ {\rm odd}} k_\ell(t) g(\ell),\qquad
 k_\ell(t)=\frac4\pi(-1)^j\frac{t\cos(\pi t/2)}{\ell^2-t^2}.
 \tag{3}
\]
正奇整数处直接按单位坐标取值。在 $[0,\pi/2]$ 把 $\sin(t\xi)$ 以 $\pi/2$ 为中心偶反射，再作奇 $2\pi$ 周期延拓。其偶数正弦系数为零，奇数系数由 $(4/\pi)\int_0^{\pi/2}\sin(t\xi)\sin(\ell\xi)d\xi$ 给出 (3)，绝对可和。

需处理闭带分布谱。先用 $g(\alpha\cdot)$，$0<\alpha<1$，谱在带内紧集上。对上述级数先乘 Abel 因子 $r^\ell$。在任何包含缩窄谱的内紧小邻域，Poisson 平滑随 $r\uparrow1$ 在 $C^2$ 中收敛到原正弦。确实可切出同值的光滑周期部分，余部支撑有正间隔，Poisson 核及任意固定阶导数在该间隔外为 $O(1-r)$。现在用 [baseline 的闭带配对界](../../../01_基础知识/sampling_manuscript/baseline.tex) 和奇性，得 (3) 对缩窄场成立。最后用 $|g|\le\|g\|_\infty$ 及绝对可和性令 $\alpha\uparrow1$。这一步涵盖边缘频率，不需假定谱是有限测度。

### 3.2　有限时间点与无限余项

取 **lam** 的整数 $\lambda_i$、**pts** 给出的 $t_a=a/K\le N$ 和整数 $c_a$。定义
\[
 d_n=(-1)^{n-1}\sum_{i<R}\lambda_i F_{in},\qquad
 D=\left|\sum_{n=1}^R(-1)^{n-1}d_n\right|,\qquad C=\sum_a|c_a|.
\]
此处 $d_n$ 只在对偶计算中表示整数系数。以 $\sum_n d_n g(n)-\sum_a c_a g(t_a)$ 为待包络泛函。由 (3) 其奇格系数为 $(4/\pi)Z_\ell$，其中
\[
 Z_\ell=\frac\pi4 d_\ell+
 (-1)^j\left[
  \sum_{n\ {\rm even}}\frac{(-1)^{n/2}d_n n}{\ell^2-n^2}
    -\sum_a\frac{c_a\cos(\pi t_a/2)t_a}{\ell^2-t_a^2}
 \right] .
\]
$\ell>R$ 时 $d_\ell=0$，点表排除了正奇整数位置。取范数不超过 1 的任意纯交替预算 $x$，有 $xRq^R D\le C+(4/\pi)\sum_\ell|Z_\ell|$。所以
\[
 U_*=\frac{C+(4/\pi)\sum_\ell|Z_\ell|}{Rq^R D}
 \quad\text{的任一上界均能包住 } T_R .
 \tag{4}
\]
代码核对 $D>0$。对奇数 $\ell<U$，每个整数除法先向下舍入，误差各加 1 个 $S$ 单位。分母取负时照样成立，余弦表误差按分母绝对值计入。$\pi d_\ell/4$ 一项误差再加 $\lceil e_p|d_\ell|/4\rceil$。最后整体取绝对值再加误差，避免破坏大项抵消。

令 $U>\max(R,N)$ 为偶数，$J=R+24$。对 $\ell>U$ 以 $1/\ell$ 作几何展开，对 $j=1,3,\ldots,2J-1$ 写
\[
 A_j=\sum_{n\ {\rm even}}(-1)^{n/2}d_n(n/U)^j
        -\sum_a c_a\cos(\pi t_a/2)(t_a/U)^j .
\]
因 $s^{-j-1}$ 凸，
$\sum_{\ell>U,\ \ell\ {\rm odd}}\ell^{-j-1}\le 1/(2j U^j)$，在每个 $[\ell-1,\ell+1]$ 用中点估计即可。于是 $\sum_{\ell>U}|Z_\ell|$ 至多
\[
 \sum_{j=1,3,\ldots,2J-1}\frac{|A_j|}{2j}
 +\sum_{(D_0,N_0)=(\sum_{\rm even}|d_n|,R),(C,N)}
  \frac{D_0(N_0/U)^{2J+1}}{2(2J+1)(1-(N_0/U)^2)} .
\]
$A_j$ 在公共分母 $(KU)^j$ 上用整数合并，余弦表误差分子以 $e_c C(NK)^j$ 覆盖。最后以向上取整的头尾和、$\pi$ 和 $q^R$ 下端代入 (4)。**dual_tail_hi** 是尾项对式 (4) 的贡献上界，并非最终区间宽度。

## 4　搜索与失败记录

[首两轮整数见证](finite_first.json) 中前 4 行用 $M=8R$，后 4 行用 $M=16R$，上方约束来自截断奇格上的线性规划。初次 $R=32$ 交替下界只有 7.020581793，没有判出高于 $T$。在把大正弦项与余项分别转为双精度后才相减的初版中，该窗上界搜索也发生相消，严格复算上界为 4629352.241569077。改为先用整数把两项合并再转浮点，且增大下界周期，第二次同窗外包为 [7.768616882, 8.676029433]。早期见证只保留用于外包核验的整数，搜索本身不作为证据。

最终搜索令 $M=32R$。令 $r(\theta)=1/\omega'(\theta)$，从 $x=Rr(\theta)$ 对应的相位 $(x\omega(\theta)-R\theta)/\pi$ 选起点。固定 $M-R+1$ 个候选极值位置，用线性方程同步求正弦权、交替峰幅和 $R$ 个低阶矩。再取网格局部极值及一次 Newton 校正更新峰位，仅将所得系数作为见证。上界侧复用这些位置解一个对偶方程，匹配前 $M$ 个奇格系数，让其余不确定度由 (4) 消化。辅助场只需有界，采用 $M=8R$ 的单次线性规划。试图对 $R=64$ 辅助场继续加密线性规划时遇到求解时限，最终直接核验第一轮即可满足严格 $\eta<1$。核验器不要求已找到全部极值、求解器达到最优、候选恰为极值点或周期场就是全问题最优解。

独立只读审查检查了闭带极限、角频率归一化、正交补矩、快速 Fourier 取整预算、式 (2) 与奇格尾项，未另行运行数值程序。执行方使用单线程 py312 复核整数见证。结果属于内部有限窗证书，仍待外部审查。
