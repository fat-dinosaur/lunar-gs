# R153 · 半整数移动与离散下界

逐段对应 `c7d05a9` 的 [lower.tex](../R151/lower.tex)。记 $F(u)=R\tanh u$，$M_g=\|g\|_\infty$，用 [MESH.md](MESH.md) 证明的移动后估计。特别注意主项两侧要用**同一份精确权重**，只作可比估计会丢失 $2/\pi$。

## 第 2–39 行 · 节点、侧边及奇数组

$\alpha=\kappa+8/r^2$ 满足中心修正规则，$D\ell=\ell+8Lr$。$\rho$ 偶，$\theta=1/2$，故 $v_{-1-j}=-v_j$。配对后可用相反的实符号使每对因子之积偶且尾部趋 1。取整也按对进行。$F'=R\operatorname{sech}^2$ 且 $|(\log F')'|\le2$，故 $|v|\le2\ell$ 范围内半格位移对应的条带位移为 $O(e^{4\ell}/R)$，这里 $R-|F(2\ell)|\asymp Re^{-4\ell}\to\infty$。保持顺序和对称，最小正节点仍 $\asymp1/r$。

$w$ 在实轴上精确等于
$$
 e^{-x^2}\frac{(\sin^2(rx)+\sinh^2 1)^2}{(1+r^2x^2)^2}.
$$
所以它严格为正，$|(\log w)'|\lesssim r+|x|$。复平面用 $\operatorname{sinc}z=\tfrac12\int_{-1}^1e^{izs}ds$ 得 $|w|\le e^{4-x^2+y^2+4r|y|}$。这说明引入虚移 $\pm i$ 可避免主节点刚好落在实零点。

从 $[\ell-3/4,\ell-1/4]$ 删去所有节点半径 $2\eta/\ell$ 的邻域。相交的邻域仅 $O(\ell)$ 个，固定 $\eta$ 足够小后仍有点 $U_0$。把 $F(U_0)$ 舍入到最近半整数，再取逆得到 $U$，改变量 $O(e^{2\ell}/R)=o(\eta/\ell)$。故左右边同时满足实位置及节点间隔要求。所有 $|v_j|<U$ 已舍入，窗内实整数不可能是节点。$(-1)^n\operatorname{sgn}(u_n J(u_n))$ 是实奇数组。不需要指定外部未知整数上的插值。

## 第 41–68 行 · 轮廓

对 $y\ne0$，$g_y$ 的总变差为 $2g_y(0)$，节点计数差一致有界。上、下边 $|y|=v_*=L-1/\ell$ 上，$g_y(0)=O(1/\ell)$，$\rho$ 至多 $O(\ell)$，$\int g_y=\pi/\ell$。由
$$
 |\Im F|=\frac{R|\sin(2y)|}{\cosh(2x)+\cos(2y)}
 \gtrsim Re^{-2\ell}/\ell>1
$$
可用 $|g(F)/\sin\pi F|\lesssim M_g e^{-\delta|\Im F|}$。剩下的指数
$$
 t\Re\operatorname{sech} u-\delta|\Im F|
 =t\frac{\cos v_*}{\cosh x+\sin v_*}=O(1).
$$
故水平边贡献 $O(M_g e^{4Lr})$，因为 $\int(1+|x|)e^{-x^2}dx$ 有界。只需考虑 $M_g\le 2e^\ell$。

竖边上可将 $g_0$ 截为 $\min(g_0,g_0(\eta/\ell))$，节点和不变，连续积分至多 $O(\ell)$，计数误差 $O(\log\ell)$。指数外因子的倒数至多 $e^{O(\ell)}$。若 $|\Im F|<1$，则 $|\sin(2y)|=O(e^{2U}/R)=o(1/\ell)$，而 $L-|y|\ge1/\ell$，只剩 $|y|\lesssim e^{2U}/R$。此时 $|\Re F(\pm U+iy)-F(\pm U)|=O(Re^{-2U}y^2)=o(1)$，半整数位置确保正弦分母模有固定下界。若 $|\Im F|\ge1$ 则直接用上段商界。两侧合计至多 $O((1+\ell)\exp(-U^2+O(\ell)+4Lr))=o(1)$。围道不接触 $u=\pm iL$。

## 第 70–105 行 · 两套留数与同权比较

$F$ 只在实轴取实值。节点处留数为 $v_jw(v_j)g(b_j)/(J'(v_j)\sin(\pi b_j))$，故模至多 $M_g W_j$。非零样本处，分母正弦的导数是 $\pi(-1)^n F'(u_n)$，符号与所选数组抵消，留数
$$
 A_n=\frac{|u_n|w(u_n)}{\pi F'(u_n)|J(u_n)|}>0.
$$
原点由 $u$ 消去简单极点。未放入局部求和的其他样本也均非负。

令 $H=h(v_j)$，$T_j=\epsilon F'(v_j)H$。由 $|h'|\le1$、$\rho\asymp 1/h$、新节点计数间距 $1+o(1)$，取固定小 $\epsilon$ 可使 $|u-v_j|\le2\epsilon H$ 的各区间互斥。最小 $|v_j|\gtrsim1/r$ 且 $H\le1/r$，可同时避开原点。靠侧边时 $H\asymp1/\ell$，再取 $\epsilon$ 小于由 $\eta$ 决定的常数，避免越过 $U$。每段的 $F$ 像覆盖 $[b_j-T_j,b_j+T_j]$，因为 $F'$ 在此段的比值介于 $e^{-4\epsilon H}, e^{4\epsilon H}$。最小 $T_j\gtrsim R e^{-2\ell}/\ell\to\infty$。

设 $x=u_n,v=v_j,k=|n-b_j|\le T_j$，则有精确恒等式
$$
 \frac{A_n}{W_j/(\pi k)}
 =\frac{|x|w(x)}{|v|w(v)}
  \left|\frac{(x-v)J'(v)}{J(x)}\right|
  \frac{k}{F'(x)|x-v|}.
$$
三项各自的对数绝对值依次为 $O(|x-v|/H)$、$O(|x-v|/H)$、$O(|x-v|)$。第一项用 $1/|x|\lesssim r$，且 $r+|x|\lesssim1/H$，后者在 $|v|\le1$ 用 $1/H\ge r$，在 $1<|v|\le\ell$ 用 $1/H\gtrsim\ell$。第二项直接积分删点对数导数，第三项用 $F'$ 的对数导数界。合并 $|x-v|\lesssim Hk/T_j$，得到比值 $1+O(k/T_j)$。误差逐样本至多 $O(W_j/T_j)$，整个窗口只付 $O(W_j)$。每侧从 $1/2$ 起的倒数和为 $\log T_j+O(1)$，故贡献至少 $W_j(\kappa\log T_j-O(1))$。

## 第 105–128 行 · 权重与最终系数

$P=\sum_{|v_j|<U}W_j$ 包含全部围道内节点。首个正节点的 $v_j\asymp1/r$，$h(v_j)\asymp1/r$，$w(v_j)\asymp1$，故单项已给 $P\gtrsim e^{D\ell}/r^2$。这一步只要求下界的量级，不用它替换总权。令 $B(v)=1+|v|+\log(1+r|v|)$，则
$$
 \log T_j\ge\log(R/r)-C B(v_j).
$$
由短区间不交及对数导数界，$h(v_j)|v_j|w(v_j)B(v_j)$ 至多为常数乘该区间上 $|v|w(v)B(v)$ 的积分。换元 $s=r|v|$ 给出
$$
 \sum_j W_j B(v_j)\lesssim
 \frac{e^{D\ell}}{r^2}\int_0^\infty
 \frac{s(1+s+\log(1+s))}{(1+s)^4}\,ds
 \lesssim P .
$$
此处仍只在围道内求和。分子多出的 $|v|$ 解释了 $r^{-2}$ 而非 $r^{-1}$。边界积分除以 $P$ 后至多 $O(r^2e^{-4Lr})+o(1)$。逆时针留数定理和三角不等式遂给
$$
 \kappa\log(R/r)-O(1)
 \le\frac{\sum A_n}{P}\le M_g+o(1).
$$
主项来自两个半格调和和与中心宽度 $R/r$，系数 $\kappa/3$ 不依赖 $P$ 的精确渐近常数。
