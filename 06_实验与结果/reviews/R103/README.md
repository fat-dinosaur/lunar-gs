# R103　临界插值半径和半轴极值

**范围。** 固定 $0<B<\pi$ 的一维实奇带限问题，取标准光滑代表，范数为全实轴一致范数。$T=\pi(1-q^2)/\sqrt q$，$q=\tan^2(B/4)$，$h=\cos(B/2)$。任意正半窗样本与纯交替样本的可行半径分别记为 $Rq^R t_R$ 和 $Rq^R T_R$。以下为项目内部数学证明，未外审，无真实测高或影像实验。

**主要结论。** [第二阶段极限定理](LIMIT.md) 与 [英文技术附录](../../../01_基础知识/sampling_manuscript/airy.tex) 给出
\[
 t_R/T=1+\Gamma h^{1/3}R^{-1/3}+o_B(R^{-1/3}),\qquad
 T_R/T=1+\Gamma h^{1/3}R^{-1/3}+o_B(R^{-1/3}).
\]
$\Gamma$ 是与 B 无关的半轴 Airy 泛函最大值。现有严格界为 $0.04006<\Gamma<0.464$。初稿 (41) 给出稍宽的区间，收紧依据见下。未确定最优数值、唯一性、下一阶或带宽随 R 变化的结论。对于超额恰为 $\Gamma h^{1/3}R^{-1/3}$ 的预算，有限窗误差的符号还可能决定数据是否可行。

## 证明路线

1. [第一阶段登记](PLAN.md)。[有理滤波](TRANSFER.md) 在整个三次转折层严格限幅。[全轴估计](GLOBAL.md) 覆盖两个端点及 $x/R$ 无界的情况。[反射补矩](RADIUS.md) 使每一项指定样本精确成立。[临界增量](CRITICAL.md) 得到等号处的 $1/(2R)$ 修正。对应英文稿为 [endpoint.tex](../../../01_基础知识/sampling_manuscript/endpoint.tex)。
2. [第二阶段登记](BLOWUP_PLAN.md)。[缩放上界](AIRY.md) 先对交替半径抽取同一弱星极限，再对任意固定 L 作 Poisson 分割，用低阶矩证明半轴支撑。依赖 R102 `a8b9308` 的 `HARMONICS.md` 式 (13) 及 R112 `c15e966` 的窄片和泄漏估计，英文为 `threshold.tex` 的 `th:localized`。
3. [整函数插值](PRODUCT.md) 用三次旋转乘积和梯形公式余项证明每个半轴场的目标极限存在，级数形式见 (13)，可取 $-\infty$。非正余项保证上半连续性，紧性给出最大值。
4. [反向逼近](REVERSE.md) 用可消极点的有理加权保持目标值和全轴限幅，构造带控制余项的解析乘子。[折叠与回代](LIMIT.md) 利用附加低端振幅的负共轭对称性，把零点变为积分内部点。先固定乘子再让 R 增长，最后才提高逼近精度。
5. [英文附录](../../../01_基础知识/sampling_manuscript/airy.tex) 的 `ai:inside` 另证最优权的已有结论适用于 $\limsup_R(R/h)^{1/3}(x_R/T-1)<\Gamma$ 且 $x_R\to T$ 的预算。证明另需切线估计，不能直接对增量的余项求导。

## 两个数值界的收紧

**上界。** R116 在 `9846810` 的 `PRODUCT.md` 第 3–4 节将本目录 [PRODUCT 式 (24)](PRODUCT.md) 中的 $0.085$ 提高到 $0.102$。因 $Q(y)>3/20$ 实际覆盖 $0\le y\le4$，在 (20) 中可保留 $0<t<8$，而 $\int_0^8\beta(t)t^{-4/3}dt>0.54$。于是 (29) 的 $0.165$ 减至 $0.148$，给 $\Gamma<0.464$。逐项有理核验已写入英文 `ai:series`。R117 在 `03ebb36` 核对了半轴抽取，固定 L 的精确 Poisson 质量为 $aL/(a+L)$，$a=2k/h$。取 $L=\sqrt k$ 时质量与 L 的差不趋零，不能改用同步极限。

**下界。** 令 $a_*=1/30000$，取 $g_*=f_0+a_*\Pi$，符号见 [REVERSE](REVERSE.md)。由 $Z\ge-2.5$ 和 $\zeta(4/3)\ge3.5$，$0\le c<A$ 有 $\log\Pi(c)\le25/28$。$c\le0$ 则 $0<\Pi(c)\le1$。$c\ge A$ 时用 $Q\le1/3$ 得 $\operatorname{Re} E(c e^{i\pi/3})\le 11/60$，由 (33) 得 $|\Pi(c)|<2$。全轴 $|\Pi|<2.5$，于是 $c\le100$ 用 [TRANSFER 式 (1)](TRANSFER.md)，$0.99991+2.5/30000<1$。当 $c=n^2\ge100$ 时，原驻相主振幅改为
\[
 H_0(in)-iL/n,\qquad 0<L=2D a_* e^{2\operatorname{Re}E(c e^{i\pi/3})}<10^{-4}.
\]
由 $|\operatorname{Im}H_0(in)|\le0.123/n$，主模平方至多 $1-1.39/n^2$，加回 $5.5/n^3$ 驻相余项后至多 $1-0.145/n^2$。取 [REVERSE 式 (37)](REVERSE.md) 的 $P_N=0,Q_N=a_*$，后续 Fourier 驻相、移轴和有限窗构造仍适用，故 $\Gamma\ge 1/25+2D/30000>0.04006$。详见英文 `ai:perturb`。

## 复核入口

[certify.py](certify.py) 只依赖 Python 标准库整数。启用断言，单线程在本目录运行

~~~powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B certify.py
~~~

重放通过全部 216 个半单位区间。附录英文合编检查使用原 `main.tex` 的临时副本，在 `transition` 后临时加入 `endpoint`、`threshold`（`71b364b`）和 `airy`，然后载入原 `frames`。禁用 shell escape 的 pdfLaTeX 三遍得到 99 页，末遍无未定义引用、溢行或缺字。原主入口的编译开关由总控维护。
