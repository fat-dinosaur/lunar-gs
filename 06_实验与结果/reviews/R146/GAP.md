# 中心缺口区的匹配指数

[总览](README.md) · [乘积估计](PRODUCT.md) · [闭带修复](EXTEND.md)

固定 $\kappa<c<1$，设 $t/\ell\to c$。以下用 [公式 (2) 的密度](PRODUCT.md)。
为区分极限和每个 R 的参数，记
$$
b=\sqrt{1-a^2},\qquad D(d,a)=\pi db/2,\qquad
\Lambda(d,a)=d(a-b\arcsin a),\qquad
F(d,a)=D(d,a)+\Lambda(d,a)=d(a+b\arccos a).
$$
$F(c,0)>1>F(c,1)$，且在 $0<a<1$ 对 a 的导数为 $-ca\arccos(a)/b<0$。故存在唯一 $a_*\in(0,1)$ 使 $F(c,a_*)=1$。
记 $\lambda=\Lambda(c,a_*)$，则 $0<\lambda<1$。本页证明
$$
\mathcal M_R(\pi-t/R)-\kappa\log R
=\exp((\lambda+o(1))\ell).
\tag{14}
$$
这只给出增长指数。其左右极限通过固定 a 逼近，未要求乘积估计在 $a\to0$ 或 $a\to1$ 时一致。

## 1. 实轴上界

取固定 $a>a_*$ 且 $a<1$，令 $A=(1+\epsilon)R$，选足够小的固定 $\epsilon>0$ 令 $F((1+\epsilon)c,a)<1$。下文 $d=tA/(R\ell)$，写 $D,\Lambda,F$ 时采用这个 d 和所选 a。

对每个 n 令 $v=\operatorname{artanh}(n/A)$，分别选择避开 v 的节点平移参数，使 v 距全部节点至少 $\eta/\ell$。依 [乘积估计第二节](PRODUCT.md) 取
$$
H_n(z)=J(u)/J(v),\qquad u=\operatorname{artanh}(z/A).
$$
分母模长至少 $\exp(-F\ell-O(\log\ell))$，故 (9) 可取 $K=\exp(F\ell+O(\log\ell))=o(\log R)$。另一方面，对 $|\Im u|\le1/\ell$，
$$
|J(u)|\le \exp(-D\ell+O(\log\ell)).
$$
在 (10) 所需的实段上以半径 $\eta_\epsilon R/\ell$ 作圆，取 $\eta_\epsilon$ 足够小，整圆的 u 坐标均在上述窄带内。故
$$
|H_n'(x)|\le R^{-1}\exp(\Lambda\ell+O_\epsilon(\log\ell)).
$$
利用 $H_n(n)=1$，在 (10) 中减去基数和，每项的 $|x-n|$ 均可消去，总差至多 $\exp(\Lambda\ell+O_\epsilon(\log\ell))$。基数和由最近项和两侧调和和界为 $\kappa\log R+O(1)$。外段峰值为 $o(\log R)$。对任意 $s>\lambda$，只要 a 足够靠近 $a_*$，再取小的 $\epsilon$，即得全轴线性扩展范数至多 $\kappa\log R+e^{s\ell}$。

## 2. 在零点支撑上限制解析修正

固定 $0<s<\lambda$。取 $0<a<a_*$ 足够接近 $a_*$，再取 $A=(1-\epsilon)R$、$\epsilon>0$ 足够小，使
$$
F((1-\epsilon)c,a)>1,\qquad
\Lambda((1-\epsilon)c,a)>s .
\tag{15}
$$
对实际的 $d=tA/(R\ell)$，两个不等式仍有固定正裕量。取 $\theta=1/2$，构造 [乘积 J](PRODUCT.md)。节点关于零对称，全部落在 $|\tanh v_j|>a$。乘积在实轴中央缺口内没有零点，可令其在那里为正。

以下只用一份事先固定的实奇数据，原样本写成 $f_n=(-1)^n a_n$。先在 $0<|n|\le aA/3$ 取 $a_n=\operatorname{sgn}n$，其余暂取零。称此部分为中心数据。还要在 $aA\le |x|\le A$ 附近加入少数局部换号块，称为附加数据。详细取法如下。

- 在正段 $[aA,A]$ 两端及中间等分点布置 $1+\lceil e^{2\ell}\rceil$ 个标记。每个标记附近放两个半整数 $b_+,b_-$，取最靠近标记减、加 $2w$ 的半整数，$w=\lfloor R e^{-12\ell}\rfloor$，平局取较小者。每个半整数左右各 w 个整数上置 $a_n=\sigma\operatorname{sgn}(b_\sigma-n)$，其中 $\sigma=+1,-1$。
- 负段按奇反射，零点仍为零。大 R 时各块互不重叠，和中心区相距正比例的 R，且完全在记录内。附加数据非零项数 $O(R e^{-10\ell})$。每个支撑位置到两种符号的半整数均至多 $O(R e^{-2\ell})$，负侧反射仍保留两种符号。

反设存在实插值 g 满足 $\|g\|\le\kappa\log R+e^{s\ell}$。记 G 为完整基数和，$C_0,C_1$ 分别为中心、附加基数和除以 $\sin\pi z$ 的有理函数，即各自的 $\pi^{-1}\sum a_n/(z-n)$。令
$$
V(z)=(g(z)-G(z))/\sin\pi z .
$$
V 在由 $\pm(R+1/2)$ 起割的域上解析，在 $|\Re z|\le R+1/2$ 内为 $O(\log R)$，理由与 [正密度区的 (12)](POSITIVE.md) 相同。因此 $|x|\le(1-\epsilon/2)R$ 时 $|V'(x)|=O_\epsilon(\log R/R)$。

在 $b_\sigma$，自身块对 $\sigma G(b_\sigma)/\sin\pi b_\sigma$ 贡献 $\kappa\log w+O(1)$，其余最坏损失至多 $O(1+\log(R/w))=O(\ell)$。故
$$
\sigma V(b_\sigma)\le e^{s\ell}+O(\ell).
$$
将两种单侧界各自移至相邻任意支撑位置，额外代价为 $O_\epsilon(e^{-\ell})$，从而
$$
|V(x)|\le e^{s\ell}+O_\epsilon(\ell),\qquad aA\le |x|\le A .
\tag{16}
$$
该估计不预设插值器线性。附加块数量虽多，却只占极小比例。下一步须把它们在远处的积分单独移线。

## 3. 中心留数不能由支撑上的修正抵消

设 $v_*=L-1/\ell$，选 $U\in[\ell-1,\ell]$ 使 $\pm U$ 距实节点至少常数乘 $1/\ell$，由最小间距与对称性可取。在矩形 $|\Re u|\le U,|\Im u|\le v_*$ 上积分
$$
\frac{u e^{-u^2}}{J(u)}
\left(\frac{g(z)}{\sin\pi z}-C_1(z)\right)
=\frac{u e^{-u^2}}{J(u)}(V(z)+C_0(z)),
\qquad z=A\tanh u .
\tag{17}
$$
这个等式在积分前已消除全部附加样本的极点。即使某个实零点恰好映到附加样点，也只有 $1/J$ 的简单极点可能贡献。实割线以外的未知样本不会进入。

**围道上界。** 在竖边 $|\Re z|=A(1+O(e^{-2U}))$，中心有理项为 $O(1)$，V 为 $O(e^\ell)$，$1/|J|=e^{O(\ell)}$，所以高斯使积分可忽略。水平边上 $|\Im z|\gtrsim A e^{-2\ell}/\ell>1$。由 (1)、(6) 及带宽增长界，$g/\sin$ 那一部分积分至多 $\exp(\ell+O(\log\ell))$。

只对 $C_1$ 那一部分，将上下水平边各移至同侧 $|\Im u|=1/\ell$。两条平行线之间 J 和有理项均无奇点。整个移动区
$$
|\Im z|=\frac{A|\sin(2\Im u)|}{\cosh(2\Re u)+\cos(2\Im u)}
\gtrsim A e^{-2\ell}/\ell,
\qquad |C_1(z)|\le O(\ell e^{-8\ell}).
$$
新水平边上 (3)、(6) 给 $1/|J|\le\exp(F\ell+O(\log\ell))$，竖向连接段仍被高斯压住。故这部分至多 $\exp((F-8)\ell+O(\log\ell))$ 加可忽略项。不能直接在最初的高水平边上用 $C_1$ 的粗界乘 $1/J$，因为 $\Re\operatorname{sech}u$ 在上边中央可以达到 $\ell$ 量级。

**两类留数。** 一类在 $v_j$。因 $|A\tanh v_j|>aA$，此处 $C_0=O_a(1)$。由 (7)、(16)，共 $O(\ell^2)$ 个支撑点贡献的留数绝对和至多
$$
\exp((D+s)\ell+O_\epsilon(\log\ell)).
$$
另一类在 $u_n=\operatorname{artanh}(n/A)$，$0<|n|\le aA/3$。留数恰为
$$
\frac{u_n e^{-u_n^2}\operatorname{sgn}n}
{\pi A\operatorname{sech}^2u_n\,J(u_n)}.
$$
它们全为正。只取 $A/\sqrt\ell\le n\le2A/\sqrt\ell$，其中 $u_n\asymp1/\sqrt\ell$。由 (3) 在中心的光滑偶性及第 2 节的离散化估计（见 [PRODUCT](PRODUCT.md)），
$$
\log(1/|J(u_n)|)\ge F\ell-O(\log\ell).
$$
故中心留数和至少 $\exp(F\ell-O(\log\ell))$。因 (15) 保证 $F>1$ 和 $F>D+s$ 都有固定正裕量，支撑留数和围道积分相加也无法抵消它，与留数定理矛盾。

以上对任意 $0<s<\lambda$ 排除 $\kappa\log R+e^{s\ell}$ 以内的峰值。与第 1 节合并即得 (14)。中心数据的作用是迫使留数同号，稀疏换号块的作用是限制支撑上的补偿，两者都属于同一奇数组。
