# 一般有界双场的噪声增量

[R073 主审查](README.md)　这是预案后推导。沿用主定理的一维模型，可沿格轴作二维推广。保持 $0<B<\pi,\ 0<t\le1/2$ 固定。相较于只在奇测度子类中的上界，这里保留了物面只需有界、两世界可独立选择的条件。

## 一　新增结论

对 $\epsilon=q^R$ 有
$$
\boxed{
\frac{M_R(q^R)-M_R(0)}{q^R}
=\log R+\gamma_E-\log h+
\frac1\pi\int_0^\pi x\cot(tx)\,dx+
\frac{\pi}{\sin(\pi t)}
+O_{B,t}(R^{-1/4}) .
}
\tag{1}
$$

其中 $q=\tan^2(B/4),\,h=\cos(B/2)$。同一证明适用于 $\epsilon$ 为 $q^R$ 的任意固定正常数倍，左侧相应改为 $[M_R(\epsilon)-M_R(0)]/\epsilon$。$t=1/2$ 时后两个常数之和为 $2\log2+\pi$。**不假设、也没有证明 $M_R(0)/q^R$ 收敛。** (1) 给出噪声增量的加法常数，不可直接删去 $M_R(0)$。余项次数仅为充分估计。

证明的核心是在保持原物面范围的条件下，把无噪极值与两类扰动分开。符号均按[原文](../../../01_基础知识/bandlimited_noise/THEOREM.md)。$D=F-G$，$E=F(\cdot+t)-G(\cdot-t)$。用 $U_o(x)=(U(x)-U(-x))/2$ 表示奇部，$U_e$ 表示偶部。频谱积分中的变量改用 x，空间坐标用 z。

## 二　可用很小的物面代价实现两类指定误差

下面只涉及**另造的校正场**，不要求未知的 F、G 频谱为测度。校正的首、次帧差目标分别写为 $2j_n,2k_n$，$|n|\le R$，每项 $|j_n|,|k_n|\le\epsilon$。所有代价估计均为底层有符号辐射的上确界，已计入 $1/H(B)$。令
$$
\tau_R=\epsilon q^{-R}/\sqrt R,\quad
x=2\arcsin(\sqrt L\sin(\phi/2)),\quad
s=\cos\phi=\frac{\cos x-1+L}L .
$$

**任意两组奇数据。** 将原文的 $\epsilon\Lambda$ 分别替换成线性泛函
$\mathscr J(\sin(nx))=j_n,\ \mathscr K(\sin(nx))=k_n$。
用 $B_l(x)=\sin x\,W_l(s)$。取 $\mu$ 为下列密度的推前，$\nu$ 同理换用 $\mathscr K$，
$$
\frac1{\pi\sqrt L}\frac{\sum_{l<R}\mathscr J(B_l)\sin((l+1/2)\phi)}{\sqrt{1-L\sin^2(\phi/2)}}\,d\phi .
$$
正交性保证 $\int\sin(nx)d\mu=j_n$。所需系数满足
$$
|\mathscr J(B_l)|\le C_B\epsilon q^{-l}/\sqrt{l+1}.
$$
理由是 $\sin x\,T_k(-s)$ 在 $x=\pi-y$ 的展开中，除 $\sin y\cos(ky)$ 外其余各项的正弦系数全非负，所以绝对权和至多 $J_k+2$。再用 $B_l$ 的余弦前缀和及几何级数即得。因而两测度变差均为 $O_B(\tau_R)$。加权变差 $\int |d\mu|/\sin(tx)$ 及 $\nu$ 的相应量为 $O_{B,t}(\tau_R\log(R+1))$，由 $\sin(tx)\ge c_{B,t}\phi$ 和 $\int_0^\pi|\sin((l+1/2)\phi)|d\phi/\phi=O(\log(l+2))$。

取光学校正
$$
J(z)=\int\sin(xz)d\mu,\quad
C(z)=\int\cos(xz)\frac{\cos(tx)d\mu-d\nu}{\sin(tx)},\quad
\Delta F=C+J,\quad \Delta G=C-J .
$$
首帧差等于 $2J$，次帧差等于 $2\int\sin(xz)d\nu$。校正代价至多 $C_{B,t}\tau_R\log(R+1)$。中心导数增量为
$$
\Delta F'(0)=J'(0)=\sum_{n=1}^R a_{n,R}j_n+O_B(\epsilon/R),
\tag{2}
$$
由带内 $|x-P_R(x)|=O_B(q^R/\sqrt R)$ 与变差界可知。$a_{n,R}$ 为原微分器 $P_R$ 的正弦系数。

**仅前 K 项非零的偶数据。** 设 $0\le K\le R$，$|n|>K$ 的目标全为零。改用
$\mathscr J(\cos(nx))=j_n,\ 0\le n\le R$，
$\mathscr K$ 同理。取 $\mu$ 为下式推前，
$$
\frac2\pi\sin(\phi/2)\sum_{l=0}^R
\mathscr J(W_l(s))\sin((l+1/2)\phi)\,d\phi .
$$
由半整数正交性，配对任意 $\cos(nx)$ 恰得目标。$W_l(s(x))$ 的每个余弦系数模至多 $C_B q^{-l}/\sqrt{l+1}$。因为它是 $1+2\sum_{k=1}^l(-1)^k T_k(-s)$，而 $\int_0^\pi |T_k(-s(x))|dx$ 由 $x=\pi$ 附近的二次端点给出同一类型的界，其他部分更小。因此系数泛函作用后只多 $(K+1)\epsilon$ 因子。前面的 $\sin(\phi/2)$ 抵消了 $1/\sin(tx)$ 在低频的奇点。设
$$
P(z)=\int\cos(xz)d\mu,\quad
S(z)=\int\sin(xz)\frac{d\nu-\cos(tx)d\mu}{\sin(tx)},\quad
\Delta F=S+P,\quad \Delta G=S-P .
$$
此时首帧差等于 $2P$，次帧差等于 $2\int\cos(xz)d\nu$。物面校正代价至多 $C_{B,t}(K+1)\tau_R$。上述两类推前测度均为实测度。按正余弦各自除以 H 即得到带内有符号辐射。

## 三　偶乘子的格上权重

记
$$
d(x)=-x\cot(tx)/2,\quad e(x)=x/(2\sin(tx)),\quad
d_n=\frac1\pi\int_0^\pi d(x)\cos(nx)\,dx
$$
并类似定义 $e_n$，正负下标相同。它们是将偶函数从 $[-\pi,\pi]$ 周期化所得的双边傅里叶系数。对任意两个全域有界的差场，在本题的带宽和噪声条件下有
$$
[d(D)+e(E)]\!(0)=
\sum_{|n|\le R}(d_nD(n)+e_nE(n))
+O_{B,t}\big((q^R+\epsilon)/\sqrt R\big).
\tag{3}
$$

这里需要说明为何能用**整周期**的系数。原文的带内切比雪夫系数对去常数后的偶项非负，各阶至多 $C_{B,t}q^k/(1+k)^{3/2}$。原文只需 $1/(1+k)$，加强如下。两函数在 $u=\sin^2(x/2)$ 中对 $u=1$ 的首个可能非整数幂为 $(1-u)^{1/2}$。令 $u=L(2+z+1/z)/4$，$|z|=q^{-1}$ 上只有正实一点触及 1，且导数非零。把 Laurent 系数的积分圈向外推过一小段，割线跳跃在 $z=q^{-1}(1+y)$ 附近为 $O_{B,t}(\sqrt y)$。由 $\int_0^\eta y^{1/2}(1+y)^{-k-1}dy=O(k^{-3/2})$ 即得。两乘子在此复邻域内无其他极点，因为 $t\le1/2$。切比雪夫项对应 $T_k(2u/L-1)$。

由[主审查](README.md)的有界算子论证，截到 R 次的带内算子误差至多 $O_{B,t}(q^R/R)$。另一方面，作为全格三角系数，$T_k(-s)$ 绝对权和至多 $q^{-k}$，所以无限展开在整周期绝对收敛，截断后权和差 $O_{B,t}(1/\sqrt R)$。其和在 $|x|<\pi$ 由解析延拓与对应乘子相同，在端点由连续性相同。对已知窗内误差至多 $2\epsilon$ 的样本由此得到 (3)，无需给窗外未知项赋小值。

由于 e 的各项在移位 $\pi$ 后余弦系数非负，$\sum_{n\in\mathbb Z}|e_n|=e(\pi)$。又 $d_0<0$，d 递增，分部积分得
$$
|d_n|\le\frac{d(\pi)-d(0)}{\pi n}
=\frac{1/(\pi t)-\cot(\pi t)}{2n}\le\frac1{\pi n},\qquad n\ge1.
$$
末步用 $1/y-\cot y$ 在 $(0,\pi/2]$ 递增。再分部积分，两组非零系数均为 $O_t(n^{-2})$。

另有 $|a_{n,R}-2(-1)^{n-1}/n|\le C_B/\sqrt R$，对全部 $n\ge1$ 一致（超阶补零）。这可直接用带外的积分尾项证明。$\int_0^\pi|\sin x\, T_k(-s(x))|dx\le C_B q^{-k}/k$，因为 $\sin x$ 在指数增长的二次端点多消失一次，其他部分可吸收。乘 $c_k$ 后可积求和，展开在 $x<\pi$ 收敛到 x，尾和 $O_B(R^{-1/2})$。所以取充分小的固定正常数 $c$，当 $1\le n\le c\sqrt R$ 时有
$$
|a_{n,R}|/4\ge |d_n|.
\tag{4}
$$
其余下标的 $\sum|d_n|$ 仅 $O_{B,t}(R^{-1/2})$。这是首帧偶误差除中心点之外不能再贡献一个常数的原因。

## 四　上界

只需估计 $F'(0)$，负向可将两场同时取亮度互补。将两物面与对方的反射版本平均。对应光学场为 $(F(x)+G(-x))/2$、$(G(x)+F(-x))/2$，仍合法。新差场为 $D_o,E_o$，第一光学场在零点的导数为 $D'(0)/2$。对该对减去第二节的奇校正，取
$j_n=D_o(n)/2,\ k_n=E_o(n)/2$。所得双场在窗内精确无噪，底层取值在 $[-\eta,1+\eta]$ 内，其中 $\eta=O_{B,t}(\log R/\sqrt R)$。两者关于半亮同时缩小 $1/(1+2\eta)$ 即回到合法范围，且保留共同无噪观测。因此由 (2) 和 $M_R(0)=O_B(q^R)$，
$$
\tfrac12D'(0)\le M_R(0)+\sum_{n=1}^R
\tfrac{a_{n,R}}4[D(n)-D(-n)]+O_{B,t}(q^R\log R/\sqrt R).
$$

原世界的 $F'(0)=D'(0)/2+[d(D)+e(E)]\!(0)$。代入 (3)，每对 $D(\pm n)$ 的最大贡献是
$4\epsilon\max(|d_n|,|a_{n,R}|/4)$。由 (4)，全部非中心项至多 $\epsilon A_R+O_{B,t}(\epsilon/\sqrt R)$。中心项及第二帧至多 $2\epsilon(|d_0|+e(\pi))$。这给出 (1) 的上侧。

## 五　下界

取无噪近最优双场，其导数差于 $M_R(0)$ 至多 $q^R/R$。令 $K=\lfloor R^{1/4}\rfloor$，使用第二节的两类校正。

- 奇校正取 $j_n=\epsilon(-1)^{n-1}$（正 n），$k_n=0$。
- 偶校正取 $j_0=-\epsilon$，其余 $j_n=0$，$k_n=\epsilon(-1)^n$ 对 $|n|\le K$，其余为零。

在 D 的各非中心点只有奇校正，中心只有偶校正。在 E 上仅有偶校正。因而两个差场在每个已知点都满足同一个 $2\epsilon$ 预算。两个校正成本之和至多 $\eta=O_{B,t}(R^{-1/4})$。将无噪近最优物面关于半亮缩小到 $1-2\eta$ 倍后叠加校正，取值仍在单位区间。缩小只影响无噪项，未缩小噪声贡献。

奇校正贡献 $\epsilon A_R+O_B(\epsilon/R)$。偶校正的 D 为偶函数，$D'(0)=0$，由 (3) 贡献
$2\epsilon(|d_0|+e(\pi))+O_{B,t}(\epsilon/K+q^R/\sqrt R)$，其中 $e_n$ 的符号由移位后的正性决定。合并各项以及缩放损失 $O_{B,t}(R^{-1/4}q^R)$，得到 (1) 的下侧。

以上推导固定 t，有的余量含 $1/t$。它不证明一般斜向、随窗缩小的 t 或两世界强制共用一个物面时有相同的加法常数。
