# R150 · 对 R146 欠带宽常数与增量指数的反方核验

**审议结论为通过。** 在明确的固定比例极限内，未找出推翻 [R146](../R146/README.md) 两段结论的反例。另给出不依赖原稿全部技术步骤的证明。**以 $1-c$ 作分母的常数外推猜想被否决**，正密度区一个固定比例就足够，缺口区还有独立的发散反例。

[势、删点乘积、局部振幅和闭谱](FACTORS.md) · [固定矩形与单侧短块两条下界](TESTS.md)

核验基线 `1ad8241`，R146 目录树对象 `ea7434f09fa426bcb48a4d1e13f4247a9fb66401`。输入仅为该版 R146 的六份数学文本及下列公开前置。全篇 $\ell=\log\log R$，$\kappa=2/\pi$，$B=\pi-t/R$，$t/\ell\to c$，$H_R=\kappa(\log(R/\ell)+\gamma+\log8)$，均取自然对数。$\mathcal M_R$ 指闭带、全轴范数的逐数组最坏最小峰值或最小线性插值范数，也包括奇数据与奇延拓版本。限实或复标量，一维无噪声整数窗 $[-R,R]$。

## 两个短反证

**第一条只用正密度的单侧界。** 取 $c=1/\pi$，在 [TESTS 第 2 节](TESTS.md) 固定 $\alpha=7/(3\pi)>\kappa$，无需让它贴近分界。由该下界与临界上界，

$$
 \liminf_{R\to\infty}
   [\mathcal M_R(\pi-t/R)-\mathcal M_R(\pi)]
 \ge\kappa\log\frac{\kappa}{\alpha-c}
 =\kappa\log(3/2)
 >\kappa\log\frac{\pi}{\pi-1}.
$$

最后严格大于只需 $\pi>3$。右端正是猜想增量。临界上界可用 [R143 第 146–242 行](../R143/main.tex) 的 $h=0$ 情形，或将 [FACTORS 第 4 节](FACTORS.md) 中正密度核取 $d=0$。放开 $\alpha$ 取极限后，真正的增量为 $\kappa\log2+o(1)$。更一般地，在 $0<c<\kappa$ 上真正增量为 $\kappa\log(1/(1-c/\kappa))+o(1)$。比例的归一化不能互换。

**第二条只用粗的临界上界。** 取 $t/\ell\to9/10,\ A=9R/10,\ a=b=1/\sqrt2$。则实际 $d=tA/(R\ell)\to81/100$。以下不等式有严格裕量，

$$
 F\to\frac{81(1+\pi/4)}{100\sqrt2}>1,\qquad
 \Lambda\to\frac{81(1-\pi/4)}{100\sqrt2}>\frac1{10}.
$$

例如对第一项用 $567/400>\sqrt2$，第二项用 $\pi<22/7,\sqrt2<3/2$。[TESTS 第 3 节](TESTS.md) 的反证只要求 $F>1,\ \Lambda>s$，因此最终 $\mathcal M_R(\pi-t/R)\ge\kappa\log R+(\log R)^{1/10}$。在 $\pi$ 用截断 sinc 插值已有 $\mathcal M_R(\pi)\le\kappa\log R+O(1)$。故即使不使用 R143 的加性常数，任何有限常数增量也无法覆盖这条序列。

## 两段判定及量词

**正密度区。** 对每条 $t/\ell\to c\in(0,\kappa)$ 的序列，

$$
 \mathcal M_R(\pi-t/R)=H_R-\kappa\log(\kappa-c)+o(1).
$$

先固定 $\epsilon>0$ 使 $(1+\epsilon)c<\kappa$，再选 $(1+\epsilon)c<\alpha<\kappa$。上界给 $\limsup(\mathcal M_R-H_R)\le-\kappa\log(\alpha/(1+\epsilon)-c)$。下界对每个固定 $\alpha>\kappa$ 给 $\liminf(\mathcal M_R-H_R)\ge-\kappa\log(\alpha-c)$。先过 R 极限，再让上下各自的 $\alpha$ 逼近 $\kappa$，最后上界取 $\epsilon\downarrow0$。两侧参数从未要求相等。正密度下界独立复算时只用粗删点估计，原稿中精细的乘积振幅只在本复核的上界使用。

**中心缺口区。** 设 $\kappa<c<1$，令 $b=\sqrt{1-a^2}$，

$$
 D(d,a)=\pi db/2,\quad F(d,a)=d(a+b\arccos a),\quad
 \Lambda(d,a)=F(d,a)-D(d,a).
$$

$F(c,0)>1>F(c,1)$，中间导数 $-ca\arccos(a)/b<0$。故 $F(c,a_*)=1$ 有唯一解。$\lambda=\Lambda(c,a_*)=1-D(c,a_*)$ 满足 $0<\lambda<1$。记 $E_R=\mathcal M_R-\kappa\log R$。

- 固定 $s>\lambda$，先取 $a>a_*$ 足够接近，再选固定小 $\epsilon>0$，使 $F((1+\epsilon)c,a)<1$ 且 $\Lambda((1+\epsilon)c,a)<s$。上界允许 $\ell^{O(1)}$ 因子，最终 $E_R\le e^{s\ell}$。
- 固定 $0<s<\lambda$，先取 $a<a_*$ 足够接近，再选小 $\epsilon>0$，使 $F((1-\epsilon)c,a)>1$ 且 $\Lambda((1-\epsilon)c,a)>s$。下界以同一实奇数组排除低峰解，最终 $E_R\ge e^{s\ell}$。

因每个不等式均有固定裕量，以上把极限参数换为实际参数合法。两者合并给 $E_R$ 最终为正且 $\log E_R/\ell\to\lambda$。仅有 $t/\ell\to c$ 时不能把 $o(1)\ell$ 降成 $O(1)$，没有证明前因子或等价常数。

**分界和对称性。** 固定 R 时增大 t 只会缩小可行带。对 $t/\ell\to\kappa$，先用任意固定 $c_-<\kappa<c_+<1$ 夹逼，再令 $c_\pm\to\kappa$，即得 $\mathcal M_R-H_R\to+\infty$，且对每个固定 $\eta>0$ 有 $\mathcal M_R-H_R=o(e^{\eta\ell})$。这里 $a_*(c_+)\to0$，$\lambda(c_+)\to0$。两段证明都不能直接代入 $\kappa$。尤其无法据此确定 $\mathcal M_R-\kappa\log R$ 的符号。精确序列 $t=\kappa\ell$ 的额外多项式上界另见 [FACTORS 末段](FACTORS.md)。

下界用实奇数据并容许任意延拓。复延拓取实部保样值，谱反射仍在对称闭带内。上界中节点平移和卷积核均按位置预定，矩阵逆也与数据值无关，故是单个实线性算子。有实基函数 $e_n$ 时范数等于 $\sup_x\sum_n|e_n(x)|$，复化后不变。奇数据对输出取奇部保持样值、闭谱和范数界。这给出四种代价与实复两类标量的共同夹逼。没有把取虚部的构造本身当成复线性。

## 原证明的高风险点

| 基线原文 | 反方检查和判定 |
|---|---|
| [PRODUCT 38–72](../R146/PRODUCT.md) | 原文借助解析延拓的分支计算可由实主值积分与混合边值直接替换。中心最大值、支撑平台和正密度平势一致。整条带内相位正弦有额外零点，原稿用实零乘积避开了该问题。 |
| [PRODUCT 76–120](../R146/PRODUCT.md) | 节点计数误差可对任意删点一致控制。单有 $O(1/\ell)$ 的振幅误差不足以过常数项，实导数也要受控。窄带调和比较给出独立证明。 |
| [EXTEND 23–41](../R146/EXTEND.md) | 下边值的谱方向、$2i$ 因子、取虚部和反射都一致。必须用平顶截止并对开集作分布恒等，样点误差只能在原闭带内回填。 |
| [POSITIVE 59–109](../R146/POSITIVE.md) | 上边有理基数项确须另移到低处。半格移动对象为解析商 V。原非中心项用首块和倒距离尾估计，损失为 $O(1+\log\ell+|v_j|)$，足以抵消该权重尾。另给不需近割点估计的固定矩形版本。 |
| [GAP 47–69](../R146/GAP.md) | $w=\lfloor R e^{-12\ell}\rfloor$ 发散，远小于标记间距。反射后两种方向都在。移动 $O(R e^{-2\ell})$ 与导数 $O(e^\ell/R)$ 相乘为 $O(e^{-\ell})$。原式 (16) 有效。 |
| [GAP 73–106](../R146/GAP.md) | 原式 (17) 要先消去附加整数极点。辅助有理项移线高度至少为常数乘 $R e^{-2\ell}/\ell$，与 $O(R e^{-10\ell})$ 个样本给出 $O(\ell e^{-8\ell})$。节点恰逢整数也无双极点。另用不移线的单侧短块直接核算所有留数。 |

## 证据范围

逐式核对 [R136 的基数核与增长界](../R136/cardinal.tex)、[分块和半格约定](../R136/lower.tex)、[仅适用于小比例的修复](../R136/below.tex) 和 [R143 的临界常数与相位比较](../R143/main.tex)。未把 R136 的 $t=o(\ell)$ 修复估计用于固定正比例，也未以 R120 的首项代替增量控制。两条下界及替代上界步骤见上文所链完整推导。未检查其他同轮初稿，未新增文献检索，不判断优先权。此结论为内部数学复核，没有用有限样本拟合指数。

另外核对三份审查文档的相对链接，将行内与行间共 513 段数学表达式单独提取到临时 TeX 文件，使用 `pdflatex -interaction=nonstopmode -no-shell-escape -halt-on-error` 编译成功，未见公式错误。此步只检查语法，证明依据是以上推导。
