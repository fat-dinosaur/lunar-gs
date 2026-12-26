# 无噪首常数的整合备注

[baseline.tex](baseline.tex) 为英文 LaTeX 章节，可直接接在 [scalar.tex](scalar.tex) 之后。底稿为 [R086 BASELINE](../../06_实验与结果/reviews/R086/BASELINE.md)（d057fde），沿用 [R077 的载波思路](../../06_实验与结果/reviews/R077/LIMIT.md) 和 [R080 的联合极限](../../06_实验与结果/reviews/R080/TRANSFER.md)。英文稿自含证明，没有引用这些内部稿件的标签。未在本次任务中核查外部文献，不据此认定文献优先权。

## 结论与使用范围

令 $q=\tan^2(B/4)$。在实轴限幅为 1、闭谱 $[-B,B]$、整数窗 $|n|\le R$ 的一维实函数空间上，
$$
 D_R(0)=\left(\pi\tan(B/4)+o(1)\right)q^R .
$$
对 $B$ 在 $(0,\pi)$ 内的紧子区间一致。$D_R$、$X_B$、$\mathsf S_R$、$\mathcal T_j$ 与 scalar.tex 一致。这里控制的是被采样的函数本身。未施加双帧同像、卷积前半亮限幅或一致的频谱总变差预算。下界例每个窗都有有限测度谱，上界允许分布谱。

| 标签 | 用途 |
|---|---|
| ba:main，ba:limit | 无噪定理和主公式。 |
| ba:radius，ba:order | 零样本半径与闭谱分布的统一阶数控制。 |
| ba:moments，ba:series | 消失的余弦矩和带内微分展开，包括系数渐近。 |
| ba:profile，ba:evaluation | 每个固定偏移的归一化矩子列极限及其在 $-q$ 的取值。 |
| ba:boundary，ba:modulus，ba:gamma | 真实物面振幅传递到解析边界约束的锐系数。 |
| ba:weight，ba:outer，ba:upper | 权的消因子、显式外函数、上极限。 |
| ba:synthesis，ba:amplitude | 正弦积分逐窗精确合成、实轴一致限幅。 |
| ba:accuracy | 不可把 $o(q^R)$ 直接用作任意细噪声的误差界。 |

## 推导核账

1. 上极限采用每窗分别距上确界 $q^R/R$ 以内的奇函数。分布支撑在闭带时，余弦收敛只需闭带的三阶导数界，再用带端 Taylor 延拓和缩带截断。所有负频极限为零排除了两处角端点支撑项。未假定上确界达到，未交换单个固定函数的极限和上确界。
2. 取正频支的 $1/2$、余弦展开 $2/\pi$ 和余弦相消支的 $1/2$，相乘为 $1/(2\pi)$。驻相后换元，得到 ba:gamma。实值联合密度除常数外只有一阶谐波，故 $|\Gamma|\le1/2$。限幅若改为半亮增量的 $1/2$，才会出现 R080 的 $1/4$。
3. $r=1/\omega'$，$r'\omega'=-\omega''/\omega'$。权 $\sin\omega\sqrt{\pi r'\omega'/2}$ 化简为 $\sqrt\pi\,b h|1-z|^{3/2}/(2|1+z|^{1/2})$，其中 $b=\sin(B/2)$，$h=\cos(B/2)$。取外函数后乘 $\sqrt{\pi/h}$ 于 $-q$ 处求值，恰为 $\pi b/(1+h)$。除以外函数的盘内上界由有界正则化再取极限，避免仅凭边界模直接断言解析商有界。
4. 下界先固定 $0<\rho<1$，显式逐窗构造使 $u_{R+j}=\sqrt R[z^j]A_\rho$。动驻点、退化边界 $|x|/R=1/b$ 与无穷远一并检查。内角截断宽度在 $R\to\infty$ 后趋零，最后才让 $\rho\uparrow1$。所得下界是整个序列的下极限。
5. 若后续章节独立证明临界增量 $(D_R(q^R)-D_R(0))/q^R=\log R+\gamma_E-\log h+o(1)$，则可直接相加得到临界绝对常数 $\gamma_E-\log h+\pi\tan(B/4)$。仅用当前 scalar.tex 的有界加法余项无法单独推出该临界常数。若 $\epsilon\ll q^R$，仍须以精确 $D_R(0)$ 作增量基准。

## 测编

本机 TeX Live 2026，pdfLaTeX，11 pt article，amsmath、amsthm、amssymb、mathtools、bm、booktabs，标准 theorem、lemma、proposition、corollary、remark、definition 环境。两次分别按单独输入 baseline.tex 以及先输入 3457b93 的 scalar.tex 再输入 baseline.tex 进行，每种入口各编译两遍。禁用 shell escape，使用 draftmode。第二遍日志无未定义引用、重复标签、overfull 或 underfull，只有 draftmode 的正常提示。已清理本次临时日志和辅助文件。未生成 PDF 或检查整篇最终出版模板的版面。
