# 正侧最小尺度的反查

原稿 [第 241–280 行](../R197/main.tex) 在 $L\downarrow0$ 时保留了因子 $L$。以下是主持人读过该段后给出的加强核验。仍以同一轴向积分为起点，换成组内一条轴以强制切平面最大值非负，再保留准确的一阶导数。全程不需要随机子集或稳定性引理。记 $\lambda(c)=\phi(c)/Q(c)$ 和 $a(c)=\lambda(c)/c-1$。

**结论。** 存在绝对 $K_0>0$。对所有 $c\ge1,\ 0\le K\le K_0$，有
$$
 D_+(c,K)=a(c)K+O(K^2/c^2).
$$
下界只需两条单位方向。因 $a(c)\asymp c^{-2}$，这是对极小预算的一致相对估计。特别地，不能把正侧 $L$ 换为 $L^2$，也不需要在 $L$ 上加一。此处的 $K_0$ 固定且充分小，没有断言增长预算下的最优正侧常数。

## 1. 统一上界

只需 $0<L=cV\le K_0$，$V=0$ 时直接取单点。写 $G=Zu+Y$，其中 $u=a_1$，$Z$ 是标准一维高斯，$Y$ 是独立的正交补高斯。令
$$
 \rho_i=a_i\cdot u,\quad x_i=c(a_i-\rho_i u),\quad
 N=\max_i x_i\cdot Y.
$$
由于 $\operatorname{diam} A\le\sqrt{2\pi}V$，$\rho_i\ge1-\pi V^2\ge1/2$，$|x_i|\le\sqrt{2\pi}L$。$x_1=0$ 保证 $N\ge0$，对 $Z$ 用 Jensen 得 $EN\le L$。原稿第 173–183 行的高斯指数界在此给出 $E\exp(N/L)\le e^{1+\pi}$。取 $K_0\le1/2$，由 $\sup_{s\ge0}s^2 e^{-s/2}<\infty$ 得
$$
 E e^N N^2\le C L^2,\qquad E e^N N\le EN+E e^N N^2\le L+CL^2.
$$

给定 $Y$，选最小的 $z_i=(c-x_i\cdot Y/c)/\rho_i$，以下省索引。因 $z\le z_1=c$，有 $x\cdot Y\ge c^2(1-\rho)\ge0$。设 $H=x\cdot Y-|x|^2/2,\ U=x\cdot Y-|x|^2,\ b=U/(c\rho)$。则 $U_+\le N,\ U_-\le2\pi L^2$，$H\le N$。把这个候选代入 $J$ 后单独积掉 $Z$ 得 $Ee^H\le J$，只用了该索引不依赖 $Z$。故
$$
 E e^H U_+\le L+CL^2,\qquad E e^H U^2\le CL^2.
$$
由 $z=c\rho-b$ 完成平方，
$$
 Q(z)/Q(c)=e^H\lambda(c)\int_0^\infty e^{-c\rho s} e^{-(s-b)^2/2}\,ds.
$$
函数 $v\mapsto e^{-v^2/2}$ 的二阶导数绝对值至多一，故对一切 $b$ 和 $s\ge0$，
$$
 e^{-(s-b)^2/2}\le e^{-s^2/2}(1+s b_+)+b^2/2 .
$$
对前两项置 $t=\rho s$，利用 $e^{-t^2/(2\rho^2)}\le e^{-t^2/2}$。常数项乘 $\lambda(c)$ 后至多 $1/\rho$。因 $\int_0^\infty t e^{-ct-t^2/2}dt=1-c/\lambda(c)$，线性项至多 $a(c)U_+/\rho^3$。余项至多 $\lambda(c)U^2/(2c^3\rho^3)$。综上，
$$
 R-J\le E e^H\left[\rho^{-1}-1+a(c)\rho^{-3}U_++\frac{\lambda(c)}{2c^3\rho^3}U^2\right]
 \le a(c)L+C L^2/c^2 .
$$
这里 $\rho^{-j}=1+O(V^2)$ 对 $j=1,3$ 成立，$0<a(c)\le c^{-2}$ 来自 Mills 两界。所有误差均保留 $c^{-2}$，不依赖点数或维数。取 $L\le K$ 得上界。

## 2. 两条方向就能达到一阶

取 $a_\pm=(\cos\theta,\pm\sin\theta)$，$0\le\theta<\pi/2$，则 $M=\cos\theta\,Z+\sin\theta\,|W|$，$Z,W$ 独立标准正态。令 $\gamma=\sqrt{2/\pi}$，$L=c\gamma\sin\theta$，可令 $L$ 恰为 $K$。直接积给 $J=2\Phi(c\sin\theta)$ 和
$$
 R Q(c)=2\int_0^\infty Q(c\sec\theta-w\tan\theta)\phi(w)\,dw .
$$
在任一远离 $\pi/2$ 的闭角区间，可用 $C_c(1+w)\phi(w)$ 控制导数。对 $\theta$ 求导时被积式成为
$2\sec^2\theta(w-c\sin\theta)\phi(w)\phi(c\sec\theta-w\tan\theta)$。
两密度的乘积为 $(2\pi)^{-1}e^{-c^2/2}\exp(-(w-c\sin\theta)^2/(2\cos^2\theta))$。积分得
$$
 \frac{d}{d\theta}\{RQ(c)\}=\pi^{-1} e^{-c^2/(2\cos^2\theta)}.
$$
以 $l=c\gamma\sin\theta$ 作变量，记 $b_l=l/(c\gamma)$。于是
$$
 \frac{d(R-J)}{dl}
 =e^{-c^2 b_l^2/2}
 \left[
 \frac{1+a(c)}{\sqrt{1-b_l^2}}\exp\!\left(-\frac{c^2 b_l^4}{2(1-b_l^2)}\right)-1
 \right]=a(c)+O(l^2/c^2).
$$
最后一步使用 $b_l^2=O(l^2/c^2)$、$c^2b_l^4=O(l^4/c^2)$，外因子偏离一的 $O(l^2)$ 只乘 $O(c^{-2})$。从零积分得 $R-J=a(c)K+O(K^3/c^2)$。这给出更小的下侧余项。

最后，$a(c)=(\lambda(c)/c)\int_0^\infty t e^{-ct-t^2/2}dt$。只积到 $1/c$ 即有 $a(c)\ge e^{-3/2}/(2c^2)$，换元 $t=v/c$ 也得 $c^2 a(c)\to1$。故二点例在 $K$ 充分小时确为正。结合原稿负侧粗界，$D_-=O(K^2/c^2)$，所以充分小预算的绝对误差上确界也取正侧。固定 $c=1$ 令 $\theta\downarrow0$ 已可否定正侧二次界。
