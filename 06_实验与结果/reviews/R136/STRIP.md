# R136 增补 · 对数坐标给出的尖锐过渡猜想

2026-12-27 在独立的 R143 回复前登记。设 $\ell=\log\log R$。沿 $R\to\infty$、$h\ge0$、$h\to0$，对 R132 的四种代价和实复标量，检验

$$
 \mathcal M_R(\pi+h)=\frac2\pi\left(\log\frac{R}{Rh+(2/\pi)\ell}+\gamma+\log8\right)+o(1).
$$

尤其在 $h=0$ 时，原 R128 有界余项应收敛到 $(2/\pi)(\gamma+\log(4\pi))$。尚未验证。优先审查下述上下界能否独立闭合。在 $Rh/\ell\to\infty$ 保留原登记的高次 sinc 平均与整数带宽夹逼。新增工作集中于 $0\le Rh\le C\ell$。旧计划未预见全过渡公式。

**低峰构造。** 取 $A=R(1+1/\ell)$，$u=\operatorname{atanh}(x/A)$，双割线域变为半宽 $\pi/2$ 的水平条带。选择 $\sigma=\pi/N\lesssim h+(2/\pi)(\ell-o(\ell))/A$。在截断基数和中减去 $\sin\pi x\, T(x)$ 后恰为双 sinc 延拓，$T=\pi^{-1}\sum a_n(1-\operatorname{sinc}(\sigma(x-n)/\pi))/(x-n)$，其中 $a_n=(-1)^nd_n$。T 的频率测度总变差 $O(R\sigma)=O(\ell)$。每个频率保留 $[-h,h]$ 内部分，余下 $e^{i\lambda\tanh u}$，$|\lambda|\le(\sigma-h)_+ A$。对余项用稍宽一点的 u 频带 $\Omega$ 近似，误差 $o(1/\ell)$，代价 $\operatorname{poly}(\ell)e^{\pi\Omega/2}=o(\log R)$。可对导数作傅里叶截断，偏移小量 v 后有 $e^{-v\Omega+|\lambda|\tan v}$。积分恢复原函数时只除去高频，低频不得在零处硬除。组合为下半平面解析、增长至多 $e^{h|\Im z|}$、在实区间实值的载波。沿 R128 作非负窄带平滑、调制、样本修复。区间外轴上代价 $o(\log R)$。检查线性、外带、边界与平滑误差。

**反向不等式。** 取 $A=R+1/2$，$q(u)=hA\tanh u+\omega u$，$\pi\omega/2=\ell+\ell^{3/4}$。用 $q(u_j)=j\pi$ 作为跳点，$x_j=A\tanh u_j$。取奇数据 $a_n$ 等于 $\operatorname{sign}\sin q(\operatorname{atanh}(n/A))$，整数零点向右取值后奇反射，原点置零。令 $G$ 为截断基数和，$V=(g-G)/\sin\pi z$。在条带积分
$$
 \frac{e^{-\ell^{1/3}u^2}V(A\tanh u)}{\sin q(u)}.
$$
上下边取 $|\Im u|=\pi/2-1/\ell$，分母的 $e^{h|\Im z|}$ 正好抵消带宽增量。外侧竖边可先取至无穷。实轴留数给有权交替和，误差 $o(\ell^{-1/6})$。权重 $p_j=e^{-\ell^{1/3}u_j^2}/q'(u_j)$ 集中在 $u=0$。在 $|u_j|\le\ell^{2/5}$ 将 V 从跳点移至最近半格只损失 $o(1)$。中心 $|u_j|\le\ell^{-1/12}$ 的符号和由相邻成长至无穷个交替块计算，局部长度 $D_j=\pi A/(hA+\omega\cosh^2u_j)$，调制峰值应为 $(2/\pi)(\log D_j+\gamma+\log(8/\pi))+o(1)$，用 Wallis 乘积或 R137。尾和用等相位积分分部和取整误差。原点损失有界，权重趋零。非中心先以相邻块得损失 $O(\log\ell+|u_j|+1)$，最远处高斯权重才足以直接乘 $\log R$。界定失衡、平移、半格与量词，防止把相对准确误当成加性精度。
