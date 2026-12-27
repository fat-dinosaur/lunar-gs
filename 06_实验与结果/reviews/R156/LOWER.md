# 同一份数据上的两种留数

[参数](SCALE.md) · [质心格](MESH.md) · [上界](UPPER.md)

取下界参数 $A=R$。以下在 [R151 的直接样本留数构造](../R151/lower.tex) 上引入两个不同的集中尺度。保留全部节点的近场谐和项，再加上中心缺口内另一批不重叠的正留数。

## 一、外边与符号

将 $|v_i|\le2\ell$ 的节点所对应的 $R\tanh v_i$ 对称移到最近半整数 $b_i$，平局用对称规则。$v_i$ 相应移动 $O(e^{4\ell}/R)$，并沿用移动后的记号及 J。由 (5) 格长至少常数乘 $1/\ell$，故节点不碰撞。取 $U\in[\ell-1,\ell]$，使 $R\tanh U$ 亦为半整数且 $U$ 离所有节点至少 $\epsilon/\ell$。该区间只有 $O(\ell)$ 个节点，删去它们的充分小邻域后剩有长度 $\gtrsim1/\ell$ 的区间，而备选半整数的原像间距至多 $C e^{2\ell}/R$。

用权
$$
W(u)=(u/a)^p e^{-u^2}
\{\operatorname{sinc}(u/a+i)\operatorname{sinc}(u/a-i)\}^2 .
$$
实轴上
$$
|W(x)|\asymp (|x|/a)^p e^{-x^2}(1+|x|/a)^{-4}.
\tag{15}
$$
其中 $p=0$ 时幂为一。移位因子避免实轴额外零点。对 $|n|<R\tanh U$ 令 $u_n=\operatorname{artanh}(n/R)$，取
$$
f_n=(-1)^n\operatorname{sgn}(W(u_n)J(u_n)).
$$
其余指定整数取零，$\operatorname{sgn}(0)=0$。当 $p=1$ 时该数组为奇数组。任取其实插值 g，记 $M=\|g\|_\infty$，只需考虑 $M\le 2\log R$，因为 $G_0=o(\ell)$。沿 $|\Re u|\le U,\ |\Im u|\le L-1/\ell$ 积分
$$
\frac{W(u)g(R\tanh u)}{J(u)\sin(\pi R\tanh u)} .
\tag{16}
$$

以下明确哪些费用不能乘上主项。水平边上 $|\Im z|\gtrsim R e^{-2\ell}/\ell>1$，闭带增长估计给
$|g(z)/\sin\pi z|\le C M e^{-\delta|\Im z|}$。
由 $m=O(\ell)$、$\int g_y=\pi(L-|y|)$ 和节点计数误差有界，点和 $\sum_i g_y(x-v_i)=O(1)$。又
$\Re\operatorname{sech}u-|\Im\tanh u|=\cos y/(\cosh x+|\sin y|)=O(1/\ell)$。
故两水平边积分总模至多
$$
C a^{-p}\exp(\ell+4L/a).
\tag{17}
$$
这里 sinc 的积分表示控制复增长，高斯使实部积分有界。竖边的 $1/J$ 不超过 $e^{O(\ell)}$，因到实节点距离至少常数乘 $1/\ell$，截平对数奇性后用计数误差即可。若 $|\Im z|\ge1$ 用原增长估计，否则 $|y|=O(e^{2U}/R)$，因为靠近 $\pm L$ 的另一个可能范围已被 $1/\ell$ 隔开。这时 $\Re z$ 距半整数 $R\tanh(\pm U)$ 仅 $O(R e^{-2U}y^2)=o(1)$。故竖边由 $e^{-U^2+O(\ell+1/a)}$ 压至可忽略。$1/a=o(\ell)$ 足以保证此步。

## 二、翼上谐和留数

所有非零样本留数均正，值为
$$
\frac{|W(u_n)|}{\pi R\operatorname{sech}^2u_n\,|J(u_n)|}.
\tag{18}
$$
节点留数的模不超过 $M P_i$，其中
$$
P_i=|W(v_i)|/|J'(v_i)|,\qquad P=\sum_{|v_i|<U} P_i .
$$
由 (7)、(15) 和各格宽度可知
$$
P\asymp a e^{D\ell},\qquad
\sum_{|v_i|<U}P_i\{1+|v_i|+\log(1+|v_i|/a)\}\lesssim P.
\tag{19}
$$
事实上 $P_i\asymp e^{D\ell}w_i |W(v_i)|$。翼上 $|v_i|\gtrsim a$，格长 $O(h_e)=o(a)$，在 $|v_i|\le U$ 时 $|v_i|w_i=O(1)$，所以 (15) 的量在一格内可比。令 $x=a z$ 后由 $z^{p}(1+z)^{-4}$ 对上述权的可积性得上界。$[2a,3a]$ 内完整格的总长 $\gtrsim a$ 给下界。

节点周围取互不相交的整数窗 $|n-b_i|\le T_i$，其中
$$
T_i=c_0 R\operatorname{sech}^2v_i\,w_i .
$$
固定 $c_0$ 足够小。这些窗落在矩形内且不进入 $|u|\le\beta$，因为质心与格边有正比例间距，矩形竖边处格长可比于 $1/\ell$。$\min T_i\gtrsim R e^{-2\ell}/\ell\to\infty$。令 $k=|n-b_i|$，为正半整数。由 (8)，$J(u_n)=J'(v_i)(u_n-v_i)(1+O(k/T_i))$。同样的相对界适用于坐标导数和实权的绝对值，因为 $\log|W|$ 的导数在此为 $O(1/a+|v_i|)$，乘 $w_i$ 后有界。于是 (18) 为
$$
\frac{P_i}{\pi k}(1+O(k/T_i)).
$$
误差求和仅 $O(P_i)$。两侧半整数调和和给每窗至少 $P_i(\kappa\log T_i-O(1))$。由 (6)，
$$
\log T_i\ge\log(Rh)-C\{1+|v_i|+\log(1+|v_i|/a)\}.
$$
所以全部窗共贡献至少
$$
P\{\kappa\log(Rh)-O(1)\}.
\tag{20}
$$
只取靠中心的若干节点会漏掉其余权重乘 $\log R$ 的量，不能得到 (20)。

## 三、缺口内另取中心样本

再计 $w_c\le u_n\le 2w_c$ 的整数样本。此段在 $|u|<\beta$ 内，故与上述窗口严格分离。点数 $\asymp Rw_c$，每点由 (2)、(7) 及 (15) 得
$$
|1/J(u_n)|\gtrsim e^{F\ell},\qquad |W(u_n)|\gtrsim (w_c/a)^p.
$$
这批留数和至少为
$$
c_1 a e^{F\ell} X^{-\nu}
\gtrsim P e^{\ell\Lambda} X^{-\nu}.
\tag{21}
$$
同一积分中其它未计的样本留数非负。将 (17) **只与 (21) 比较**，比值至多
$$
C a^{-p-1}(X/X_0)^\nu\exp(4L/a-K/a_0)=o(1).
$$
这里使用了 [预算表](SCALE.md) 中下界的正偏移。若预先把外边积分粗估为相对整个 $MP$ 的小量，就可能损失需要识别的正增量。

由留数定理，(20) 加上 (21) 不超过 $MP$ 加围道误差。用 (4) 得
$$
M\ge\kappa\log(Rh)-O(1)+c_2\mathcal E_p
\ge\kappa\log(Rr)+c_3\mathcal E_p.
\tag{22}
$$
最后仅吸收 $\log(r/h)=(2/3)\log X=o(\mathcal E_p)$，没有丢掉 $\log\ell$。实部投影保证同一实数据也给复插值下界。
