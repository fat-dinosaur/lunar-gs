# R118　有限窗补矩、首个修正及极限量词

本页独立核查 L99–110。使用 [FOLD](FOLD.md) 的合成公式和 [SHIFT](SHIFT.md) 的闭半平面展开。下文不把原稿引用的历史补矩结论当成额外黑箱。原构造取 $\delta=R^{-1/2}$；另述的加强仅对**固定 H** 有效。

## 1　任意指定列的精确矩

采用 $y_n=(-1)^{n-1}Rq^R d_n$，$1\le n\le R$，$\|d\|_\infty\le 2T$。若直接给未改号的样本，应先按此式还原 d。以 $\mathcal V(\sin n\xi)=y_n$ 定义线性泛函，设
$$
 u_i=\mathcal V\!\left(\sin\xi\,T_i((\cos\xi-h^2)/b^2)\right),\qquad 0\le i<R,
$$
此处 $T_i$ 在带变量时指第一类 Chebyshev 多项式。因三角基可逆，命中这些矩等价于命中 R 个正样本。写 $c_*=\sqrt{h/\pi}$，
$$
 p_{i,n}=\frac{2h^{3/2}n}{\sqrt\pi i^{3/2}}e^{-hn^2/i}\quad(i\ge1),\qquad
 \pi_n=\frac{2hn}R e^{-hn^2/R},\qquad m=\sum_{n\le R}\pi_n d_n .
$$
则
$$
 \sum_{j=1}^R(1+j)^2
 \left|(-1)^R u_{R-j}/\sqrt R-c_*m(-q)^j\right|
 \le C_B/R. \tag{D}
$$

**独立推导。** 置 $v=\pi-\xi$。令 $d_{i,n}$ 为
$q^i\sin v\,T_i((h^2+\cos v)/b^2)$ 的正弦系数，$i=0$ 时只有第一槽为 1。反射符号给
$$
 u_i=(-1)^i Rq^{R-i}\sum_{n\le R}d_{i,n}d_n .
$$
对 $i\ge1$，周期化 $\tfrac12 v e^{-iv^2/(4h)}$（此处 i 是正整数指标，指数为实负数），其正弦系数是 $p_{i,n}$。对原式在零附近用
$$
 \operatorname{arcosh}((h^2+\cos v)/b^2)=-\log q-v^2/(4h)+O_B(v^4)
$$
及 $\sin v=v+O(v^3)$。差与一阶导数在该段由下式控制，另加指数小项，
$$
 C_B(|v|^3+i|v|^5)e^{-c_Biv^2},\qquad
 C_B(v^2+i v^4+i^2v^6)e^{-c_Biv^2}.
$$
在补段，增长根模严格小于 $q^{-1}$，稍宽复邻域仍然如此，故连同一阶导数均指数小。由缩放，两个二范数为 $O_B(i^{-7/4})$、$O_B(i^{-5/4})$。Parseval 及权 $1+n^2/i$ 的 Cauchy 不等式得
$$
 \sum_n |d_{i,n}-p_{i,n}|\le C_B i^{-3/2}.
$$
将 i 视作连续参数有 $\sum|\partial_i p_{i,n}|\le C_B i^{-3/2}$（对 n 求和）。于是对 $i=R-j\ge R/2$，以 $p_{R,n}$ 代换仅损 $O_B((1+j)R^{-3/2})$。乘 $\sqrt R q^j$ 并用 $\sqrt R p_{R,n}=c_*\pi_n$ 即得 (D) 近段。其余用 $\sum_n|d_{i,n}|\le C_B$ 与几何尾，含 $i=0$。

## 2　反射项与补矩算子

记 $m_0=T M_R(-q)$，其中 $T=\pi(1-q^2)/\sqrt q$。由 $O(-q)=\sqrt{\pi qh}$，$\mathcal A_R$ 在 $-q$ 的留数为 $-q c_*m_0$，去极点后闭盘连续。故 Laurent 负频为 $A_{-j}=c_*m_0(-q)^j$。将 [FOLD 的合成式](FOLD.md) 用于 $u_i$，得到
$$
 u_i^*=(-1)^R\sqrt R(A_{i-R}+A_{-i-R})
 =(-1)^i \sqrt R\, c_* m_0 q^{R-i}(1+q^{2i}),\quad 0\le i<R .
$$
特别零阶需取两倍。设 $\lambda=m/m_0$，差矩 $e_i=u_i-\lambda u_i^*$。反射项的归一加权和 $\lesssim R^2 q^R$，所以
$$
 \sum_{i<R}(1+R-i)^2 |e_i|/\sqrt R\lesssim_{B,H}R^{-1}.
$$

**三次补矩。** 取
$$
 L(z)=\frac{(-1)^R}{\sqrt R}
 \left(\tfrac12 e_0z^{-R}+\sum_{i=1}^{R-1}e_i z^{i-R}\right).
$$
减去在 $z=\pm1$ 匹配 L 值与复一阶导数的三次以内 Hermite 多项式，所得 $A$ 在两端均至少二阶消失，圆周 $C^2$ 范数为 $O_{B,H}(R^{-1})$。以 A 替代 $\mathcal A_R$ 合成 J。因 $z^R A$ 不再有负频，余弦正交性恰恢复所有 $e_i$，多项式项只作用于 $i\ge R$。零阶半权补偿常数项的双倍。端点消失还保证 J 有闭带有限谱测度。

为核范数，令 $Z=\|A\|_{C^2}$。$A/\sin\omega$ 在两端片上的模和变差分别为 $O_B(Zr)$、$O_B(Zr^2)$。$0\le x\le R/2$ 时两相位一阶导模至少 $R/2$，单调一阶导界足够。当 $x>R/2$ 时二阶导模在零端至少 $c_BRr$、高端和内段至少 $c_B R$。二阶导界可以从相位一阶导模小于二阶下界平方根的短区间及其余单调区间分部积分得到。计入 $\sqrt R$ 后各端片贡献为 $O_B(Z\sqrt r)$、$O_B(Zr^2)$，二进求和给 $\|J\|_\infty\lesssim_B Z=O_{B,H}(R^{-1})$。故
$$
 g=\lambda g_R^*+J,\quad g(n)=y_n,\qquad
 \|g\|_\infty\le \frac{|m|}{T M_R(-q)}\|g_R^*\|_\infty+C_{B,H}/R .
 \tag{E}
$$
这是用指定列反求场，没有补后整体缩放目标。$m=0$ 时只需 J，负 $m$ 由实线性处理。

## 3　两种下界与极限次序

$\sum_{n\le R}\pi_n=1+O_B(R^{-1})$，由步长 $R^{-1/2}$ 的半轴梯形公式及指数尾得到。$M_R(-q)>0$ 对每个固定 H 最终成立。根据 (E) 先对立方体取上确界，再取允许半径，得到
$$
 \frac{t_R}T
 \ge \frac{M_R(-q)(1-C_{B,H}/R)}
 {(\sum\pi_n)(1+C_{B,H}e_R)} ,
$$
其中原取法 $e_R=R^{-1/2}$，用 [FOLD 第 4 节](FOLD.md) 的不同阻尼时 $e_R=R^{-2/3}$。该右端趋 1，故乘 T 后最终在 $2T$ 内。(B) 中的代数对变体重算只需将阻尼项代入 $\delta=R^{-2/3}$。因此
$$
 \frac{t_R}T\ge1+h^{1/3}\gamma R^{-1/3}-C_{B,H}e_R .
 \tag{F}
$$
原 LIMIT 只需 $o_{B,H}(R^{-1/3})$，(F) 的定量改进来自 [SHIFT (A)](SHIFT.md) 和固定 H 的驻相误差，对 $\Gamma$ 没有同阶推论。

令 $\Gamma=\max_{\mathcal F}J$。假定 PRODUCT 的最大值结论与上界，参考场给 $1/25\le\Gamma<0.49$。对每个 $\eta>0$，选一次配平得 $\gamma\ge\Gamma-\eta$。先固定该 H，在 (F) 中令所有整数 R 趋于无穷，再令 $\eta\downarrow0$。另一方面 AIRY (3) 给某个 $f\in\mathcal F$ 使交替半径的归一上极限至多 $J(f)\le\Gamma$。借助 $t_R\le T_R$，得到
$$
 \Gamma\le\liminf_R\frac{R^{1/3}}{h^{1/3}}(t_R/T-1)
 \le\limsup_R\frac{R^{1/3}}{h^{1/3}}(T_R/T-1)
 \le\Gamma .
$$
于是两个极限都等于 $\Gamma$。两边不必使用同一个极值场，亦无需上游另给 $t_R,T_R$ 的差距速度。$J=-\infty$ 的场不用于下界。

**量词压力测试。** (F) 的常数和起始窗长依赖配平参数。若把 $\eta$ 改成 $\eta(R)$，可用区间和范数常数完全可能比预算恶化更快。纯逻辑例子是 $z_R=\Gamma-1/\log(R+2)$，它对每个固定 $\gamma<\Gamma$ 都最终满足 $z_R\ge\gamma$，仍不具有任何代数收敛速度。此例只说明固定逼近不能推出统一速率，没有否定原模型中可能存在更锐的展开。
