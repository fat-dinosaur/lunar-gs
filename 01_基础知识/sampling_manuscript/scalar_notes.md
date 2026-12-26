# 标量证明节的整合备注

[scalar.tex](scalar.tex) 基于 068b611 的 [R082](../../06_实验与结果/reviews/R082/README.md)。正文为英文 LaTeX 片段，始于一个 section，不含导言、摘要、参考文献或双帧结论。独立预案沿用 [R082 登记](../../06_实验与结果/reviews/R082/PLAN.md)，本节没有新增数据实验。

## 可复用的接口

标签均带 sc: 前缀。下表按用途列出正文中的完整标签。

| 标签 | 可引用内容 |
|---|---|
| sc:main、sc:increment | 主定理与公式。实轴模至多 1，分布谱在闭区间内，误差是每个读数的绝对上限。给出 $\epsilon>0$ 时归一增量与 $\Phi$ 只差有界项，同时 $D_R(0)\le C_Bq^R$。 |
| sc:parameters、sc:scale | $q,\ell,W,\Phi$ 及 $a=\min(R,\ell),D=1+\log_+(R/(1+a)),L=1+a/D,V=\log(1+R/L)$。$V=\Phi+O(1)$ 的常数绝对。大写 D 与空间维数 d 分开。 |
| sc:dual | 标量精确半径和权重优化。一般分布谱上的算子范数至少为带内一致误差。 |
| sc:filter、sc:comparison | 实正弦微分器。全周期绝对权和至多 $V+C_B$，上界和总变差一致可控。$i(\xi-p(\xi))$ 在闭带上有 $L^1$ 核的 Fourier 延拓，核范数至多 $C_B(q^R+\epsilon)$。用伸缩论证闭谱端点。零噪时另有频带内及周期端点附近的误差界。常数在 $B$ 的任意固定紧子区间上一致。 |
| sc:extrap、sc:propagation | 一元切片，$B-Au^2\le b\le B$，$|w|\le A$，带内误差 $\epsilon Z$，实段 $|s|\le u$ 上 $|Q(\pi-s)|\le M$。端距 u 处误差至多 $C(1+M)e^{-cRu^2}+C(1+Z)e^{\ell-cRu^2\log(1/u)}$。可代 $M=C(u/h)S$。 |
| sc:cutoff、sc:cutoffbound | 选 $h^2=K_0L/R$ 后吸收第二个指数中的 $\ell$。若 $h>u_0/2$，则 V 有界。 |
| sc:tent、sc:tentbounds | 三角窗正弦积分 $T_h(k)$，全部实 k 的权重缺额及与符号函数的差。用的是 $(2/\pi)(1-u/u_0)/u$ 权，证明中给出 Dirichlet 积分的阻尼计算。 |
| sc:cost、sc:lower | 正弦多项式的系数代价下界，允许固定 $\delta>0$ 乘带内残差。 |
| sc:bandcost | 任意 R 次实正弦多项式 r 满足 $\|r\|_{\mathcal A}\le C_Bq^{-R}\sup_{[-B,B]}|r|$。$\mathcal A$ 范数是复指数系数绝对和。 |

复用 sc:filter 时，卷积核相位与测度表示若相反，反射测度即可。算子误差对有界闭谱输入成立，不要求频谱为有限测度。正文没有宣称对 $B\to0$ 或 $B\to\pi$ 一致。

## 对旧证明的改写

- 展宽构造与 [R082 FILTER](../../06_实验与结果/reviews/R082/FILTER.md) 相同，次数 $K=\lfloor\alpha a/D\rfloor$。变宽的基底来自[有噪局部恢复的组内独立推导](../../03_参考文献/有噪局部恢复/独立复核.md)，此次保留低频权重中精确的系数 1。
- 外推、短实段及权重缺额见 [R082 TAIL](../../06_实验与结果/reviews/R082/TAIL.md)。正文把允许切片宽度小量变化的引理独立编号，以便推广。$\log(1/u)$ 需保留到选取 h 后才可吸收。
- $\epsilon<q^R$ 的部分改用无噪最优线性权。它与比较微分器在带内相差至多 $C_Bq^R$，由 sc:bandcost 得两者的权重一范数距离有界。因此无噪最优权本身给出增量上侧。下侧直接用半径的凹性。这避开了 [R082 BASE](../../06_实验与结果/reviews/R082/BASE.md) 的精细临界常数，便于后一节单独处理。
- 本节需要的是无噪上侧。若主文另写 $D_R(0)\asymp_B q^R$，仍需另引下侧或提供无噪例。正文没有将 $D_R(0)$ 代成某个未证的常数倍极限。
- 显式参数 $\Phi$ 中的 W 与 [R071](../../06_实验与结果/reviews/R071/README.md) 的 H 差一个常数。统一估计的含义是误差增量除以 $\epsilon$ 后的加法常数。若 $\Phi$ 有界，式子本身只保证归一增量有界。

## 引文与编译

按[组内原文记录](../../03_参考文献/有噪局部恢复/原文证据.md) 建议在 sc:dual 附近或总引言引用 [Ettehad 与 Foucart，Theorem 4](https://doi.org/10.1137/20M1328476)（预印本 [pp. 8–11](https://arxiv.org/pdf/2004.00192#page=10)）。标量确定性误差、线性最优和乘积空间对偶已有明确覆盖。正文给出自包含短证。

介绍固定 Shannon 微分器时可引 [Chen 2020，Example 1](https://doi.org/10.1186/s13634-020-00668-5)。涉及其他稳定求导公式时可引 [Butzer、Schmeisser、Stens 2012，式 (16)](https://www.mdpi.com/1099-4300/14/11/2192)。相关工作可讨论 [Kircheis、Potts、Tasche 的点值采样](https://doi.org/10.1007/s43670-024-00087-9) 或 Fourier extension 与无噪点值文献，模型差别见原文记录。上述定位继承本地已核资料，本轮未重新联网核验。不据此主张文献优先权。

空白 article 入口用 amsmath、amsthm、amssymb、mathtools、bm、booktabs 及标准定理环境，在本机 TeX Live 2026 以 pdfLaTeX 的 draftmode 和禁用 shell escape 分别按 10、11、12 pt 各编译两遍。第二遍无交叉引用警告、无 overfull 或 underfull。仅检查独立入口的语法、标签和排版日志，未生成 PDF 或核对合并后的整稿版面。正文未定义自有宏。
