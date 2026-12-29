# R257 固定四世界的转折位置

这是提交 [R265 独立稿](INDEPENDENT.md) 后对照 [R257 第一节](../R257/SQUARE.md) 与 [R259 复核](../R259/README.md) 得到的补充。坐标、深度单位 m、起点和四个真世界不变。以下只在这一族中调预算，不再对所有四角模型取上确界。

## 整段预算的精确式

令 $0<t<1/4$，$\kappa=(1+t)/t$，$d_0=1-t+4t^2$，沿用 R257 的三处宽度

$$
D_A=t/(1+t),\qquad D_B=t/d_0,\qquad D_C=t/(1+2t^2).
$$

先设 $0\le\theta\le1$，令 $r=D_B/(1+\theta)$，$\tau=\theta r$。前三处的起点分别为 $1,1,1/(2t)$，真值在 A 朝深度减小一侧，在 B、C 朝增大一侧。B 可能恰好正确，故误差至少 $D_B-\tau=r$。前三处各向相应一侧移动 $\tau$，Y 取真值深度中点，误差都不超过 $r$。前三处损害至多 $\tau^2$。Y 半宽 $t^2/[2(1+t^3)]<r$ 且小于起点到下端的距离 $(1-t^3)/[2t(1+t^3)]$，所以中点合格。

令

$$
F=\frac{2t}{1+2t\tau}-\frac{2\tau}{1-\tau^2}.
$$

因为 $\tau\le8t/15$，有 $F/t\ge 2/(1+1/15)-(16/15)/(1-4/225)>0$。三个可能正确的角给出任意共享动作 $q_Y\ge F$，故 $R\ge\max(r,1/t-1/F)$。下面补足可达性。

保持 B、C 的位移为 $\tau$，把 A 的深度减量 $\xi$ 从 $\tau$ 缩到 $x=\max(0,D_A-r)$。全程合格，前三角误差至多 $r$。共面决定的 Y 逆深度从 $F$ 连续升到

$$
G=\frac{2t}{1+2t\tau}-\frac{\tau+x}{(1+\tau)(1-x)}.
$$

若 $x>0$，则 $\tau+x=D_A+\tau-r\le D_A$，且

$$
\tau-x=D_B-D_A=\frac{2t^2(1-2t)}{(1+t)d_0}
 \ge \frac45t^2>\tau x.
$$

分母至少为 1。若 $x=0$，也有 $\tau/(1+\tau)<D_A$。因此

$$
G\ge 2t-\tfrac{32}{15}t^3-D_A
\ge t+t^2(4/5-32t/15)>t+t^4 .
$$

Y 深度中点的倒数是 $Q_*=2t(1+t^3)/(2+t^3)\in(t,t+t^4)$。可选 $\max(F,Q_*)$，它不超过 $2t$，所以动作深度在起点与中点之间，Y 保护仍成立。若选到中点，则 Y 最坏误差小于 $r$。若取 $F$，最远端给出 Y 最坏误差。故

$$
\boxed{R=\max(r,1/t-1/F)}.
$$

$\theta=1$ 时 $\tau=D_B/2>t/2$，故 $F<t$，可以达到 $R=r=D_B/2$。$\theta>1$ 时固定同一个动作，预算增大而直径下界不变，仍有 $R=r=D_B/2$。

## 唯一转折与极限次序

记 $\Phi=(1/t-D_B+\tau)F-1$。超出独立半径恰在 $\Phi>0$。$\partial_\tau F\le-2$，故

$$
\partial_\tau\Phi\le2t-2/t+2D_B<0 .
$$

$\tau=0$ 时 $\Phi=1-2tD_B>0$，$\tau=D_B/2$ 时 $\Phi<0$，而 $\tau$ 随 $\theta$ 严格增。故恰有一个 $\theta_*(t)\in(0,1)$，在 $0\le\theta<\theta_*$ 有 $R>r$，在 $\theta\ge\theta_*$ 有 $R=r$。

- 固定 $\theta<1$，有 $F/t\to2/(1+\theta)>1$，$R/(r\kappa^2)\to(1-\theta^2)/2$。与原文一致。
- 改令 $\delta=1-\theta=c/\kappa$，固定 $c\ge0$。在 $t\downarrow0$ 时 $F/t=1+(c/2-1)t+O(t^2)$，$r/t\to1/2$。$c<2$ 时最终 $R=r$，包括 R259 的 $c=1$。若 $c>2$，则 $R/(r\kappa)\to c-2$。
- 在 $c=2$ 附近令 $\delta=2t+b t^2+o(t^2)$。代入 $\tau/t=(1-\delta)/[(2-\delta)d_0]$ 得

$$
\frac{\tau}{t}=\frac12-\left(\frac52+\frac b4\right)t^2+o(t^2),\quad
\frac Ft=1+\left(\frac{11}4+\frac b2\right)t^2+o(t^2),\quad
\Phi=\left(\frac94+\frac b2\right)t^2+o(t^2).
$$

$\Phi=(1-tr)F/t-1$ 在 $(t,\delta)=(0,0)$ 可去奇点后为有理光滑函数，$\partial_\delta\Phi(0,0)=1/2$。由隐函数定理或在 $\delta=2t-9t^2/2$ 处用中值定理，唯一根满足

$$
1-\theta_*(t)=2t-\tfrac92 t^2+O(t^3)
=\frac2\kappa-\frac5{2\kappa^2}+O(\kappa^{-3}).
$$

若 $\delta=2/\kappa+\beta/\kappa^2+o(\kappa^{-2})$，则 $b=\beta-2$，从精确式直接得

$$
\boxed{\displaystyle R/r\longrightarrow\max(1,\tfrac72+\beta).}
$$

特别地，$\delta=2/\kappa$ 时极限为 $7/2$。把固定 $\theta$ 的等价式直接代入 $\theta=1-1/\kappa$ 会预言线性发散，实际却最终为 1。这个反例否定换序。全体四角模型在同参数 $\theta=1-1/\kappa$ 时的上确界最终为 $\kappa+3$，也不受这个单族的无放大区约束。
