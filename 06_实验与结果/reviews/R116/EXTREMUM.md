# R116 · 上半连续性与有限值见证

**结论。** R103/PRODUCT.md 第 186 行的极值存在论证在扩充实数意义下成立。为独立确认最大值是有限实数，下面直接在半轴类中构造 $J>-\infty$ 的函数，不用从有限窗得到的候选。此见证只给负的有限值，不声称给出正的下界。

## 1　拓扑和极值方向

在 $L^\infty(\mathbb R)$ 的实单位球上取 $\sigma(L^\infty,L^1)$ 拓扑。该球弱星紧，且因 $L^1$ 可分而可度量。对任意 Schwartz 测试，$\widehat W=\pi^{-1/2}e^{it^3/3}\widehat f$ 的配对是 f 作用于一个 Schwartz 函数，故连续。负轴开集上所有紧支测试的配对为零是闭条件，因此 $\mathcal F$ 紧。这里没有将一般有界可测函数的逐点取值视作弱星连续泛函。

由 [整函数延拓](CONTOUR.md)，对固定 z，先将 $\operatorname{Ai}(u-z)$ 乘固定负侧截断，再与 W 配对，得到标准代表 $f(z)$ 的连续性。因 [零点斜率界](PRODUCT.md)，
$$
 J_N(f)=2Df(0)+Z/A+\sum_{n=1}^N
       \frac{2Df(c_n)/\Pi'(c_n)-1}{c_n}
$$
是连续实函数且随 N 递减。$J=\inf_N J_N$ 上半连续，因 $\{J<a\}$ 为开集的并。上界由上一页的通用界给出。取达到每个 $J_N$ 最大的 $f_N$，抽弱星收敛子列 $f_{N_j}\to f_*$。对固定 m，$N_j\ge m$ 时
$$
 \max J_{N_j}\le J_m(f_{N_j})\to J_m(f_*).
$$
先令 j 趋无穷再对 m 取下确界，即有 $\lim_N\max J_N=J(f_*)=\max J$。此等式只涉及同一完整可行类上的有限项截断，没有把逐点可行条件放宽成相互独立的区间，也没有将最大值与 Laplace 参数的极限交换。

## 2　不依赖外部见证的构造

令 $a\ge1$，定义支撑于非负半轴的温和分布
$$
 \rho(u)=\frac{\mathbf1_{u>0}}{\sqrt{\pi u}},\quad
 k_a(u)=\mathbf1_{u>0}e^{-au},\qquad
 W_a=(\rho-a\rho*k_a)' .
$$
撇号是分布导数。卷积在正半轴按局部可积函数定义，具有多项式增长。对 $\operatorname{Re}z>0$ 的 Laplace 变换由高斯积分及分部得
$$
 L_a(z)=\sqrt z\,\frac{z}{z+a}.
$$
取主根。令 $z=\epsilon+it$，$\epsilon\downarrow0$，左侧在温和分布上趋于 $\widehat W_a$，右侧由 $|z/(z+a)|\le1$ 与多项式界得边界值 $L_a(it)$。所以令
$$
 \widehat f_a(t)=\sqrt\pi\,e^{-it^3/3} L_a(it)
$$
便满足要求的分布恒等式。此刻只定义了温和分布，仍须独立证明实轴限幅。

对实 c，其反演为
$$
 f_a(c)=\frac{\sqrt\pi}{2\pi}\int_\mathbb R
           e^{z^3/3+cz}L_a(z)\,dt,\qquad z=1+it. \tag{A}
$$
验证如下。在虚轴上先截到 $|t|\le T$。相位 $ct-t^3/3$ 在远尾的导数模至少 $t^2/2$，$L_a(it)=O(|t|^{1/2})$，一阶导数 $O(|t|^{-1/2})$。分部一次得到紧 c 集上一致 $O(T^{-3/2})$ 的尾界。故反演分布在各紧集上由该振荡积分给出。向右平移到 (A) 时，在零点绕半径 $\epsilon$ 的右小半圆，代价 $O(\epsilon^{3/2})$。上下连接段代价各至多
$$
 C T^{1/2}\int_0^1 e^{-x(T^2-c-1/3)}\,dx=O_c(T^{-3/2}).
$$
右直线给整函数，实轴由共轭对称得实值。对任意固定 $C_0$，在 $c\le C_0$ 上利用 $|z+a|\ge a$ 得
$$
 |f_a(c)|\le C_*e^{C_0}/a,\qquad
 C_*=\frac1{2\sqrt\pi}\int_\mathbb R e^{1/3-t^2}(1+t^2)^{3/4}dt .
$$

## 3　正尾控制必须对 a 一致

对 $c\ge1$ 回到虚轴，置 $t=\sqrt c\,v$，$\lambda=c^{3/2}$，$d=a/\sqrt c$。则
$$
 f_a(c)=\frac{\sqrt\lambda}{2\sqrt\pi}
 \int_\mathbb R e^{i\lambda(v-v^3/3)} b_d(v)\,dv,\qquad
 b_d(v)=(iv)^{1/2}\frac{iv}{d+iv}.
$$
由 $|d+iv|\ge\max(d,|v|)$ 或分别在两半轴求导，有 $|b_d^{(j)}(v)|\le C_j |v|^{1/2-j}$，对所有 $d>0$ 一致。

- 在 $v=\pm1$ 附近取固定光滑分割。相位值 $\pm2/3$，二阶导数 $\mp2$。每个主项在乘外因子之前为 $\sqrt{\pi/\lambda} e^{\pm i(2\lambda/3-\pi/4)} b_d(\pm1)$。余项一致为 $O(\lambda^{-3/2})$。例如在 1 附近令 $w=(v-1)\sqrt{1+(v-1)/3}$，相位恰为 $2/3-w^2$。变换后振幅在固定支撑有一致四阶导数界。用高斯积分的傅里叶乘子差 $|e^{i\xi^2/(4\lambda)}-1|\le\xi^2/(4\lambda)$，乘振幅变换后绝对可积，得到所述余项。另一侧取共轭。
- 在 $|v|\asymp r\le1/2$ 的二进片，缩放后相位导数尺度 $\lambda r$。每片取直接估计和两次分部中较小者，得 $O(\min(r^{3/2},\lambda^{-2}r^{-1/2}))$，按 $r=1/\lambda$ 拆和为 $O(\lambda^{-3/2})$。不能在原点跨根号直接分部。
- 在 $|v|\asymp r\ge2$ 的二进片，相位导数尺度 $\lambda r^3$，两次分部给 $O(\lambda^{-2} r^{-9/2})$，可求和。余下固定非驻相片也只需两次分部。

于是存在与 a 无关的常数 K，使得
$$
 \left|f_a(c)-\operatorname{Re}\left(e^{2i\lambda/3}\frac{i}{d+i}\right)\right|
 \le K c^{-3/2}.
$$
两个驻点和 $\sqrt{\lambda}/(2\sqrt\pi)$ 恰给系数 1，主根的相位抵消 $-\pi/4$。因 $a\ge1$，
$$
 1-\left|\frac{i}{d+i}\right|
 \ge 1-(1+1/c)^{-1/2}\ge 1/(4c).
$$
先取 $\sqrt{C_0}>4K$ 且 $C_0>1$，再取 $a>\max(1,C_*e^{C_0})$。两段合并即得全实轴限幅。这一步若将余项常数允许依赖 a，选择次序便不能闭合。

故 $f_a\in\mathcal F$，且
$$
 H_{f_a}(s)=s^{-1/2}L_a(s)=s/(s+a),\qquad J(f_a)=-a>-\infty .
$$
这独立排除了全类恒为负无穷的退化情况。结合上半连续性与通用上界，确有有限实数最大值。另取 $f_j=(1-1/j)f_a$，则 $f_j$ 甚至一致收敛到 $f_a$，但对每个 j，$J(f_j)=-\infty$。因此不能把上半连续加强成连续或下半连续。
