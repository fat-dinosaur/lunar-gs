# 适用区间和引文假设

## 内部稿件的逻辑关系

核对 [crossings.tex 第 70–126 行](../R166/crossings.tex) 时以各稿在基线 `6acbe27a6` 的原陈述为准。这里只查转述、参数换算和使用方向，未重新审定旧稿的全部证明。

- [R151 定理 1](../R151/main.tex) 的 $r$ 为 $\ell^{1/3}$，恰与 R166 互逆。[R152 的已证范围第 1 项](../R152/README.md) 用分母 $\ell^{1/3}+(\kappa\ell-t)_+$。固定 $T$ 且 $|s|\le T\ell^{1/3}$ 时，分母处于 $[\ell^{1/3},(1+T)\ell^{1/3}]$，两稿都给 $\kappa\log(Rr)+O_T(1)$，这里及以下 $r=\ell^{-1/3}$。R152 第 2 项的精细常数来自左侧 $\kappa\ell-t\gg\ell^{1/3}$ 且比值趋无穷，不能代入右侧。
- 对任意 $T(R)\to\infty$，令 $s=\ell^{1/3}\min\{T(R),\ell^{1/3}\}$。它在扩大后的区间内，也满足 R166 的联合极限，正增量趋无穷。因此无法在扩大后的整个区间保留与 $R$ 无关的加性常数。只得到 $O_T(1)$ 时，代入变化的 $T$ 也没有已知的误差增长率。
- [R156 式 (23)](../R156/README.md) 与 R166 定理 1 取对数后等价。后者重写了证明。[R162 的旧审查](../R162/README.md) 中的实际根、窄割口闭谱、删点局部界、闭带增长和同权留数等疑问，在六件正文中已有对应步骤，本轮逐步核对见 [CHECK](CHECK.md) 和 [CROSSING](CROSSING.md)。R166 不需从 R151、R152 或 R157 继承渐近误差。
- [R157 修订版定理 1](../R157/main.tex) 对 $R\to\infty,\ \delta\to0^+,\ t=R\delta\to\infty$ 取全实轴一致范数。其一般及偶类首项为 $\max(P,E_*/\sqrt{2\pi t})$，奇类为 $\max(P,E_*/(2\pi t))$，其中 $P=\kappa\log R,\ E_*=\tan^{-2R}(B/4)$。在本窗 $2R\operatorname{artanh}(\sin(\delta/2))=t+O(t^3/R^2)=t+o(1)$，所以两竞争项与 $P$ 的比都趋零。R157 只给相对首项，容许比 R166 所判差值大得多的余项。其对指定数组的额外结论也有各自的比例条件。
- 在 $t/\ell\to1$ 附近，令两个**候选首项**相等，取对数后分别解 $t=\ell+\log\kappa+\tfrac12\log(2\pi t)+o(1)$ 与 $t=\ell+\log\kappa+\log(2\pi t)+o(1)$，常数分别为 $\tfrac12\log(8/\pi)$ 与 $\log4$。这两处比较和 R166 在 $t/\ell\to\kappa$ 的真实代价越界是不同命题。不能把 R166 的精度搬到 $t/\ell\to1$，也不能从 R157 的相对等价反推较早越界。

## 原始文献的适用条件

R166 只列内部稿件。以下选取与其模型容易混用的原始来源，以[项目已有书目](../../../03_参考文献/移动带宽审计/原始证据.md)作定位线索。等级均为**部分原文**，本轮实际查阅所列正文位置，俄文扫描件用原刊 PDF 可提取文本，符号不清处不作精确归属。未作全面查新、撤稿或勘误检索。均不充当 R166 定理 1 的证明前提。

1. **给定实节点的内层极值。** [Meiman 1960，§3.1–2，印刷页 516–517](https://www.mathnet.ru/php/getFT.phtml?jrnid=mmo&option_lang=eng&paperid=112&what=fullt#page=10) 设实整函数的型上限，给 $2j$ 个实节点及 $k$ 个上半平面节点，最小化整条实轴的峰值。定理 4 另需缺陷指数条件及相邻交替点间节点奇偶条件。[1961 勘误 p.438](https://www.mathnet.ru/php/getFT.phtml?jrnid=mmo&option_lang=eng&paperid=129&what=fullt) 下半页标的是原文 pp.530–531。这里取 $k=0$，奇实输入可用非零的 $2R$ 点并奇化，中心自动为零。一般实输入有 $2R+1$ 点，若按偶数点表述，应补一个外点并对其值自由取下确界。这只比对固定数据的目标，不能借其唯一性定理推本题最坏代价、线性右逆或首越唯一性。峰值极值解的唯一与带宽等号点的唯一也不同。
2. **变号节点多项式。** [Akhiezer 1952，Mat. Sb.，§§2–3，pp.418–419](https://www.mathnet.ru/php/getFT.phtml?jrnid=sm&paperid=5538&what=fullt#page=4) 讨论 $Q+Pg$ 形式并列互异节点插值。随后定理的条件包括实轴上 $P\ge0$ 及交替要求。以本窗互异实节点的简单乘积作 $P$ 必变号。平方会再固定节点导数，已改变约束。
3. **全格与有限集。** [Olevskii–Ulanovskii 2018，俄版 pp.193–194](https://www.mathnet.ru/php/getFT.phtml?jrnid=tm&option_lang=rus&paperid=3958&what=fullt#page=1) 用实轴有界的指数型整函数。定理 A 在 $\sigma<\pi$ 从全格样本控制函数，定理 B 在 $\sigma>\pi$ 插值整个有界序列。[§4.3 命题 4.2 和推论 4.1，pp.203–204](https://www.mathnet.ru/php/getFT.phtml?jrnid=tm&option_lang=rus&paperid=3958&what=fullt#page=11) 的有限集推论取整数 $\tau\ge1/(\sigma-\pi)$，$[-\tau,\tau)$ 内至少 $2\tau$ 点，$\sigma>\pi$。可取 $\tau=\lfloor R/2\rfloor,\ \sigma=\pi+1/\tau$，利用正半窗的 $2\tau$ 连续点平移及带宽嵌套，将对数阶下界传回更窄带。若仅有实奇右逆或实奇逐数组上界，可分别对正半窗实部、虚部作奇延拓后合成，至多损失因子二。这个比较不能确定 R166 的修正项。由闭带到指数型所需的方向已由 [lower.tex 的增长式](../R166/lower.tex) 覆盖。
4. **指定合成算子的范数。** [Kircheis、Potts、Tasche 2024，定理 2.2 式 (2.4)，pp.5–6](https://d-nb.info/1334350779/34#page=6) 给出了截断 Shannon 算子 $S_T$ 在 $C_0(\mathbb R)$ 上范数的对数展开，证明可在给定评价点取实符号。该合成法固定了窗外样值的处理，带边也与 R166 不同。即使某算子是可行右逆，其范数也只给 $N$ 上界，不能替代原稿同一数组上的下界。

[Grue 1985 的候选原文](https://hjemmesider.diku.dk/~grue/papers/Grue85/Grue85.pdf) 本次访问未成功，列为未核，不据此作任何归属。上述核对没有建立首创性。
