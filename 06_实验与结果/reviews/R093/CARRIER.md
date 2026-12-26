# R093　非零低阶矩的载波约束及其逆构造

沿用[主文](LIMIT.md)记号。下面把 [R086](../R086/BASELINE.md) 中依赖“低阶矩全零”的环节逐一改为几何尾控制。还需证明给定的有限窗样本能精确实现，仅在极限得到一个允许的边界函数不足以证明下界。

## 1　负频主部

沿 $m_R\to m$、$\|g_R\|_\infty\to M<\infty$ 的列，取子列使 $(-1)^R u_{R+j}/\sqrt R\to a_j$ 对每个固定 $j\ge0$ 同时成立。由乘子界，$|a_j|\le C_B M$，且取极限前模不超过 $C\sqrt{1+j}$。令
$$
 \beta=\tau\sqrt{h/\pi}\,m,\quad
 A_+(z)=\sum_{j\ge0}a_j z^j,\qquad
 A(z)=A_+(z)+\sum_{k\ge1}\beta(-q)^k z^{-k}
     =A_+(z)-\frac{q\beta}{z+q}.
$$
主文 (5) 说明负频按任意固定阶圆周导数一致收敛。正频先按圆周分布解释。这里的 $(-1)^R$ 同时乘在正负频上，有助于避免奇偶 R 的符号错误。取极限前 $u_0$ 按半权放在 $-R$ 阶。导数截断余项只取**非负频**，由主文 (6) 和几何控制，
$$
 \frac{T_R(g_R)}{q^R}\longrightarrow \sqrt{\pi/h}\,A_+(-q). \tag{11}
$$
不能在极点评价整个 A。

## 2　为何还适用全实轴载波上界

写
$$
 \omega(\theta)=2\arcsin(b\sin(\theta/2)),\quad
 l(\theta)=1/\omega'(\theta),\quad
 \phi(l)=\theta_l-l\omega(\theta_l),\quad \theta_l=l^{-1}(l).
$$
$0<\theta<\pi$，$l$ 严增于 $1/b$ 至无穷。$\phi'=-\omega(\theta_l)$、$\phi''=-\omega'(\theta_l)/l'(\theta_l)<0$。

在任意内紧段，将 $dl$ 经 $(l,R\phi(l)\bmod 2\pi)$ 推前，因 $\phi'\ne0$ 逐谐波分部积分可得弱极限 $dl\,d\alpha/(2\pi)$。再附权 $(-1)^R g_R(-Rl)$，用极限全变差支配及紧段穷竭，另取子列得密度 $G(l,\alpha)$，实值且 $|G|\le M$。为求第 $p\ge1$ 个谐波，将内紧支撑光滑 $\chi$ 配对，对应正频测试
$$
 f_R(\xi)=\int\chi(l)e^{-iR(p\phi(l)+l\xi)}\,dl .
$$
在负频和零的固定邻域连同前两阶导数快衰，可光滑切除。余下正频的奇谱恢复公式为
$$
 \mathcal P_R[f_R]=\frac1\pi\sum_{j\ge0}{}'u_j
 \int_0^\pi\cos(j\theta)\frac{f_R(\omega(\theta))}{i\sin\omega(\theta)}\,d\theta .
$$
撇号只对 $j=0$ 乘 $1/2$。这是商的余弦展开，乘回 $i\sin\xi$ 后正支为 $f_R$，负支为 $-f_R(-\xi)$，故奇谱配对需再除以二。切除误差略去。分布谱的合法性与 [R086 `2](../R086/BASELINE.md) 一致：固定紧支撑配对由 $C^2$ 范数控制，商在角端偶延光滑，系数快衰，闭带上三阶内导数一致收敛。用保持端点三阶 jet 的带外延拓，差在闭带消至三阶，收缩端部截断不改变配对。

- **高谐波 $p\ge2$。** 联合相位为 $-R(p\phi(l)+l\omega(\theta))\pm j\theta$。若 l 方向驻相，则 $\omega(\theta)=p\omega(\theta_l)$，若有解，必 $\theta>\theta_l$，故 $l\omega'(\theta)<1$。紧支撑上有统一间隙，存在 $\delta>0$ 使 $j\ge(1-\delta)R$ 时无联合驻点。$\pi$ 端偶延后同样处理，靠零已切除，沿梯度分部积分给 $O_N((R+j)^{-N})$。更低的 j 可能驻相，但由 (3)、(4) 总矩绝对值至多 $C R^2 q^{\delta R}$。所以高谐波消失。只用 $|u_j|=O(\sqrt{j+1})$ 不足以处理这个新区域。
- **第一谐波。** $p=1$ 时 l 驻相值为 $\theta$。在对应内角段
$$
 f_R(\omega(\theta))=R^{-1/2}e^{-iR\theta+i\pi/4}
 \left(\chi(l(\theta))\sqrt{2\pi l'(\theta)/\omega'(\theta)}
          +O_{C^4}(R^{-1})\right).
$$
这里可如 R086 将相位差写成负平方的一半，在紧集对光滑振幅取 Fourier 变换，估计 $|e^{-i\zeta^2/(2R)}-1|\le\zeta^2/(2R)$，参数导数也有同样界。外段分部积分。余弦正支留下 $e^{i(j-R)\theta}/2$。负支频率为 $-j-R$，求和后消失。对正支余项用四次分部积分与 $\sum_{j\ge0}(1+|j-R|)^{-4}|u_j|/\sqrt R=O(1)$，因此极限恰包含所有负频和非负频。

换元回 $dl=l'd\theta$，得
$$
 \Gamma(l)=\int G(l,\alpha)e^{-i\alpha}\frac{d\alpha}{2\pi}
   =\frac{-ie^{i\pi/4} A(e^{i\theta})}
          {\sqrt{2\pi l'(\theta)\omega'(\theta)}\sin\omega(\theta)}.
$$
实值、无高谐波意味着 $G=G_0+2\Re(\Gamma e^{i\alpha})$，故 $2|\Gamma|\le M$。于是
$$
 |A(e^{i\theta})|\le M W(\theta),\quad
 W=\sqrt{\pi l'\omega'/2}\sin\omega
   =\frac{\sqrt\pi b h}{2}|1-e^{i\theta}|^{3/2}|1+e^{i\theta}|^{-1/2}.
$$
这先在角内段按分布成立，再用实系数共轭到负角。W 可积。若分布还含两端点残余，其傅里叶系数只能是 $P(n)+(-1)^n Q(n)$ 的多项式组合。但负频端原系数几何衰减，函数代表系数趋零，取负奇偶子列得残余为零。这个环节只需负系数趋零，不要求恒为零。故 $A_+\in H^1$。

## 3　单极点插值及有限矩恢复

令
$$
 O(z)=\frac{\sqrt\pi b h}{2}(1-z)^{3/2}(1+z)^{-1/2},\quad
 I(z)=\frac{z+q}{1+qz},\quad H(z)=I(z)A(z)/O(z)
$$
分支在零点为正。$IA$ 解析且属 $H^1$，因为极点项乘 I 后为有界解析函数。边界 $|H|\le M$。先乘 $\left(\frac{1+r}2\frac{1-z}{1-rz}\right)^2$，此因子模不超过 1，除 O 后有界，故乘积在 $H^1$ 内由 Poisson 延拓得同一上界。令 $r\uparrow1$ 得盘内 $\|H\|_\infty\le M$。直接计算
$$
 O(-q)=\sqrt{\pi hq},\qquad H(-q)=\frac{-q\beta}{(1-q^2)O(-q)}
       =-\frac{\tau\sqrt q}{\pi(1-q^2)}m=-tm=:\alpha . \tag{12}
$$
这给主文 (9) 必要性。用 $A_+$ 单独除 O、把残数错当常数项或遗漏 $1-q^2$ 都会改变门槛。

**反向构造。** 先固定实系数函数 H，解析于闭盘邻域，$H(-q)=\alpha$。常值 H 即可达到最小边界范数，下一节再取非常值。为使两角端平坦，固定 $\rho<1$ 充分接近 1，取
$$
 F_\rho(z)=\left(\frac{1+\rho}{2}\frac{1-z^2}{1-\rho z^2}\right)^6,\quad
 A^\rho(z)=\frac{O(z)H(z)}{I(z)}\frac{F_\rho(z)}{F_\rho(-q)} .
$$
$|F_\rho|\le1$，$F_\rho(-q)\to1$。除以 $F_\rho(-q)$ 保持残数恰为 $-q\beta$，故边界负频部分正是 (11) 之前的负频列。端点消失因子若直接相乘、不补此分母，会改变给定样本的主阶。

为实现有限 R 的低阶矩，写
$$
 D_R^-(z)=\sum_{k=1}^R a_{-k,R}z^{-k}+\frac{q\beta}{z+q}.
$$
主文 (5) 及 $m_R\to m$ 保证其边界及任意固定阶导数均为 $o(1)$，同样适用于两端复导数。取实系数次数至多 11 的 Hermite 多项式 P，在 $z=\pm1$ 同时匹配 $D_R^-$ 的 0 至 5 阶复导数。两节点固定，系数全为 $o(1)$。令
$$
 A_R^\rho=A^\rho+D_R^--P,\qquad
 U_R(\theta)=\frac{2(-1)^R\sqrt R}{\pi}\Re(e^{iR\theta}A_R^\rho(e^{i\theta})),
 \qquad
 g_R(x)=\int_0^\pi \frac{\sin(x\omega(\theta))}{\sin\omega(\theta)}
                       U_R(\theta)\,d\theta . \tag{13}
$$
合成前 $A_R^\rho$ 只有 $-R$ 至 $-1$ 的指定负频和解析非负频。乘 $z^R$ 后无负频，取实部无折返。式 (13) 是实奇有限测度谱，$u_j=\int U_R\cos(j\theta)\,d\theta$。正阶余弦内积为 $\pi/2$，零阶为 $\pi$，恰解释了 $a_{-R,R}$ 的半权。于是全部给定矩和样本精确成立。P 不改变任何负频，固定非负频趋于 $A^\rho$ 的相应系数。

**全实轴估计。** 对固定 $\rho$，
$$
 \limsup_R\|g_R\|_\infty\le \|H\|_\infty/F_\rho(-q). \tag{14}
$$
为核对，拆为相位 $x\omega\pm R\theta$ 的两个积分，前因子为 $\sqrt R/\pi$，振幅为 $A_R^\rho/\sin\omega$ 或其共轭。在内角光滑截断中至多一支驻相，$|x|/R=l(\theta)$。主项模至多
$$
 \frac{\sqrt{2\pi}}{\pi\sqrt{l|\omega''|}}\frac{|A^\rho|}{\sin\omega}
 \le \|H\|_\infty/F_\rho(-q)
$$
因为 $l|\omega''|=l'\omega'$。略宽内段内驻相参数紧，余项一致，段外用一阶分部积分。对端距 d 的二进片，$A^\rho/\sin\omega$ 的模与 d 倍导数模在零端、$\pi$ 端分别为 $O_\rho(d^{13/2})$、$O_\rho(d^{11/2})$，修正 $(D_R^- -P)/\sin\omega$ 分别为 $o(1)d^5$、$o(1)d^6$。若 $|x|\le R/2$ 用单调一阶导数下界 $R/2$。否则用二阶导下界 $c_B R d$ 与 $c_B R$，分别损失至多 $C_B d^{-1/2}$ 与 $C_B$（已含 $\sqrt R$）。由此先取 R 极限再缩小端段，含移动驻点和无穷远的全轴上界成立。这里没有假定 $x/R$ 全域有界。

取 $H\equiv\alpha$，再令 $\rho\uparrow1$，得到 (9) 充分性，$\alpha=0$ 亦可直接只用修正。若 (9) 非一致，则取违反者子列使 $m_R$ 收敛；上构造给有界 inf，再取逼近 inf 的有界场应用必要性，矛盾。这也说明了阈值只来自一个标量，而非任意低阶矩的独立范数预算。

## 4　极点的正则项

令 $V(z)=(1+qz)O(z)$。由 $A=VH/(z+q)$，正则项
$$
 A_+(-q)=V'(-q)\alpha+V(-q)H'(-q),\qquad
 V'(-q)/O(-q)=q+(1-q^2)\left(-\frac{3}{2(1+q)}-\frac1{2(1-q)}\right)
 =-2(1-q).
$$
在单位限幅下 H 为实系数 Schur 函数。若 $|\alpha|<1$，对 $(H-\alpha)/(1-\alpha H)$ 换元 $I^{-1}$ 后用 Schwarz 引理，得 $(1-q^2)H'(-q)\le1-\alpha^2$。若 $|\alpha|=1$ 则 H 为常数。代入 (11)、(12) 即得主文 (10)，在饱和时正则项唯一。

严格内点的充分性取
$$
 H_r(z)=\frac{\alpha+r I(z)}{1+\alpha r I(z)},\quad 0<r<1.
$$
此时 $\|H_r\|_\infty<1$，$(1-q^2)H_r'(-q)=r(1-\alpha^2)$，并保留 $\alpha$。固定 r 后选 $\rho$ 使 $F_\rho(-q)>\|H_r\|_\infty$。由 (14) 充分大 R 已严格可行。先取 R 极限，正则项为 $(V H_r F_\rho/F_\rho(-q))'(-q)$，再令 $\rho\uparrow1$（因 $F_\rho'(-q)\to0$），最后 $r\uparrow1$。这证明主文 (10) 可逼近且无须整体归一化。
