# R077　单积分、紧集一致与同一物面对

[分离](SPLIT.md) · [无噪极限](LIMIT.md) · [解析乘子](VALUE.md)

## 一、直接可算的无噪常数

令 $b=\sin(B/2), h=\cos(B/2), q=(1-h)/(1+h)$。写
$$
 \xi(y)=2\arctan\big(\tan(B/2)\sin(y/2)\big),\quad
 T(y)=t\xi(y),\quad 0<y<\pi .
$$
若 $t\tan(B/2)\le1$，取 $\lambda=1$。否则取 $(0,1)$ 内唯一根
$$
 \int_0^\pi\frac{\cos T(y)-\lambda}{1-2\lambda\cos T(y)+\lambda^2}dy=0.
$$
则
$$
 \boxed{\displaystyle
 K(B,t):=\lim_R q^{-R}M_R(0)=
 \frac{\pi}{2}\tan(B/4)
 \exp\left[\frac1\pi\int_0^\pi\log\left(
 H(\xi(y))\frac{\sin T(y)}{\sqrt{1-2\lambda\cos T(y)+\lambda^2}}\right)dy\right] .}
$$
此处 $M_R(0)$ 的零表示噪声为零，步长仍为正。$\lambda=1$ 时正弦比值按 $\cos(T/2)$ 计算。若 $\lambda<1$，对数在零点仅有可积奇性，可提出 $\log(2\sin(y/2))$，其全段积分为零。

化简步骤如下。由 [LIMIT](LIMIT.md) 的权可得
$$
 \sin\omega\, k=\frac{b h\sqrt\pi}{2}
       \frac{\sin^{3/2}(\theta/2)}{\sqrt{\cos(\theta/2)}} .
$$
在 $-q$ 处取 Poisson 平均，$\log\sin(\theta/2)$ 与 $\log\cos(\theta/2)$ 分别给出 $\log((1+q)/2),\log((1-q)/2)$。与 $\sqrt{\pi/h}$ 合并即得前因子。最后用 $\tan(y/2)=h\tan(\theta/2)$ 将 Poisson 概率变成均匀概率 $dy/\pi$。$\tan(\omega/2)=(b/h)\sin(y/2)$，给出上式。由正积分特别得到
$$
 0<\tfrac\pi2\tan(B/4)\,H(B)\cos(tB/2)
 \le K(B,t)\le \tfrac\pi2\tan(B/4).
$$
左界用可行选择 $\lambda=1$，右界用 $\sin T\le|e^{iT}-\lambda|$ 及 $H\le1$。

## 二、即使 $t\downarrow0$，无噪极限仍一致

这是 [LIMIT 第 4 节](LIMIT.md) 的补充。带宽仍在 $(0,\pi)$ 内的任意固定紧集。沿趋向零的正步长序列，将第二列矩 $v_j$ 换为 $w_j=(v_j-u_j)/t$。它们也在 $j<R$ 消失，且满足相同的 $O_B(\sqrt{j+1})$ 界，因为乘子 $(e^{it\xi}-1)/t$ 在固定带内有一致光滑延拓，或直接用有界的光学差商。记对应解析极限为 $D$。原来 (5) 和 (7) 中的关键商改为
$$
 \frac{[(e^{\pm it\omega}-1)/t]A-D}
      {H(\omega)\sin\omega\,(\sin(t\omega)/t)} .
$$
在远离零频的任意固定紧段及 $\pi$ 的偶延拓处，全部参数导数界对 $t\to0$ 一致。故驻相和高谐波排除仍成立。取极限给
$$
 |\pm i\omega A-D|\le H(\omega)\sin\omega\,\omega k .
$$
两式相减得 $|A|\le H\sin\omega\,k$，同样可排除端点分布。用对应模长的外函数及 $D=0$ 达界。等价地，取有限多项式逼近时始终令 $C=A$，此时合成式中的 $(e^{-it\omega}-1)/\sin(t\omega)=-i-\tan(t\omega/2)$ 一致光滑。$H\sin\omega\,k$ 与正步长允许的 $H\sin\omega\cos(t\omega/2)k$ 只差一致趋于 1 的因子，故构造可直接沿序列使用。于是 $q^{-R}M_R(0)=K(B,t)+o_B(1)$ 对全部 $0<t\le1/2$ 一致。延拓值取上式的 $\lambda=1,\cos(T/2)=1$。**这不是直接取零步长。** 零步长时第二组等式重复，极值可远大于此渐近尺度。

## 三、同时实现有噪常数

由 [SPLIT](SPLIT.md) 和 [KAPPA](KAPPA.md)，
$$
 \frac{M_R(q^R)}{q^R}-\log R
 =\gamma_E-\log h+\frac\pi{\sin(\pi t)}
 +\frac1\pi\int_0^\pi x\cot(tx)\,dx+K(B,t)+o_B(1)+O_B(1/(t\sqrt R)).
$$
固定 $B,t$ 时余项趋零，或对带宽紧集、$t\sqrt R\ge a_R\to\infty$ 一致。这个误差界本身不解决更小步长。[STEP](STEP.md) 用另一种提升证明上式不含显式余项的常数结论对 $\log(1/t)=o(R)$ 成立，且这也是必要条件。例如 $t=o(q^R)$ 时，右侧两帧常数约为 $2/t$，已超过高斯梯度粗界除以 $q^R$，任意正步长统一的有噪加法式不成立。

对每个满足收缩条件的 $R$，先取无噪最优世界对，必要时将两物面都取补以使第一世界原点导数非负，按半亮收缩后，叠加 [SPLIT 第 3 节](SPLIT.md) 的**同一组**极端误差提升，恰好达到全窗逐项数据，并在常数项精度内同时保留无噪贡献。最大值存在性可由 [R066](../R066/README.md) 的弱星紧性论证得到。若不用极值存在，也可对 [VALUE](VALUE.md) 的外函数依次作端点处理、多项式逼近及有限窗合成。给定趋零容差序列，按台阶取越来越精细的多项式，每个多项式在所有充分大 $R$ 上适用，再叠加提升。这个逐窗构造不要求两个世界共场。

还可将 $\epsilon$ 取为 $\alpha q^R$，$0\le\alpha\le A$ 且 $A$ 固定。提升线性缩放，代价与收缩比例同比，故上式改为
$$
 q^{-R}M_R(\alpha q^R)
 =\alpha(\log R+\gamma_E-\log h+C(t))+K(B,t)
   +o_B(1)+O_{A,B}(1/(t\sqrt R)).
$$
这里 $C(t)$ 是两帧附加常数，此推广仅在原提升适用的范围内陈述。一对**固定不变**的物面跨所有 $R$ 不能实现渐近最优。若固定参数下它们在无穷多个增大窗口中满足相容性，每个整数点的两组差必精确为零。再由无噪上界令 $R\to\infty$ 可知第一世界原点导数为零。
