# R099 · 对 f0e561a 的交叉审查

**结论**　盲算登记见 b323218。三阶单项乘积、截断规则的二阶权和、常数、证书的定点包含性和 39 行有限窗值均通过。发现四处交叉引用的格式问题。二阶系数属于特定截断规则，不能据此认定为最优规则的系数。

## 一、独立展开及接口

沿用手稿 $h=\cos(B/2)$、$L=1-h^2$、$q=(1-h)/(1+h)$。$0<B<\pi$。从 baseline 的积分写 $u=\gamma(v)+\log q$，有 $\cosh v=1+V(u)$。$dv/ (L\sinh\gamma)=du/\sqrt{V(u)(2+V(u))}$。对 $J_j$，$y=0$ 到双曲片终点给出 $V(-u)=\cos y-1$，因子 $1/2$ 来自双曲余弦。余下积分有界，除以 $q^{-j}/\sqrt j$ 后在内紧带宽集上一致指数小。

设 $H(u)= V(u)(2+V(u))/(4hu)$，$M(u)=V'(u)(2+V(u))/(4h)$。独立化简得到

$$
H(u)=1+Pu+Qu^2+O_B(u^3),\quad
M(u)=1+Uu+Zu^2+O_B(u^3),
$$

其中 $P=(1+5h^2)/(4h)$、$Q=(4+3h^2)/6$、$U=(1+3h^2)/(2h)$、$Z=(5+3h^2)/4$。去 $u^{-1/2}$ 及首常数后振幅为 $H(u)^{-1/2}$ 与 $M(-u)H(-u)^{-1/2}$。按 $\Gamma(3/2)/\Gamma(1/2)=1/2$、$\Gamma(5/2)/\Gamma(1/2)=3/4$ 积分，两个首校正之和为 $-U/2$。二阶和加交叉项为

$$
\frac34\left[2(3P^2/8-Q/2)+Z-UP/2\right]
 +\frac{-P}{4}\left(\frac P4-\frac U2\right)
=\frac{P^2}2-\frac{UP}4+\frac{3(Z-Q)}4=\frac{1+h^2}2.
$$

解析邻域中余项乘 $u^{-1/2}$ 后为 $O_B(u^{5/2})$，故乘积的绝对误差 $O_B(j^{-4})$ 可求尾。$c_0$ 的系数是正阶的一半。符号性证明用 $\mathcal T_j'$ 的非负余弦展开反复求导，零阶合并后的第一个正弦系数是 $c_0-c_2/2$，其余是 $(c_{n-1}-c_{n+1})/2$，缺项算零。乘 $1+\cos y$ 不破坏非负性，故 $\cot(y/2)$ 的配对确实给绝对系数和。

Abel 求和的分母为 $\cosh v-\cos y+2hr$ 乘 $1+O_B(r)$。因为 $L\sinh\gamma-2h=O_B(\cosh v-1)$，且二次及以上误差被 $C_Br^2\cosh v$ 控制，对 $v$ 的无界区间同样有效。小区间积分给 $\log(2\eta^2/w)-\eta+O(\eta^2)+o_w(1)$，另一端给 $-2\log(1-e^{-\eta})+o_w(1)$，先 $w\downarrow0$ 再 $\eta\downarrow0$，常数为 $-\log h$。尾和从 $R$ 开始，故

$$
A_R-\log R-(\gamma_{\rm E}-\log h)
=\frac{-1/2+U/2}{R}+
\frac{-1/12+U/4-(1+h^2)/4}{R^2}+O_B(R^{-3}).
$$

与 kappa.tex 完全相同。基准矩展开在**施加零样本前**已成立，故 $\mathcal R_B(P_R)=O_B(q^R)$ 可直接用。precision 的第二范数比为 $q^{-R}/R$，足以把 $P_R$ 与 $p_*$ 的残差转为 $O_B(1/R)$ 权差，精度不够传递 $\beta_B$。transition 对 $\tau<T_B$ 的 $1/R$ 项另有证明，该处加法检验为 $\alpha_B+q(2(1-q)-\tau/T_B)/(1-q^2)$，与其正文一致。

临时 11pt 入口依次拼接 scalar、baseline、precision、kappa、transition，pdfLaTeX draftmode 三遍，最终无未定义、重号、越界警告。临时文件已清理。ka:weights 实为命题，ka:exp 才是公式。建议 transition 第 58、78 行改作 `Proposition~\ref{ka:weights}`，第 544、674 行改用 `\eqref{ka:exp}`。该问题不影响数学。

## 二、enclose.py 逐式核验

**缩放矩**　以 $x=e^{-u}$ 代入上式，

$$
V=\frac{L(1-x)(1-q^2x)}{2qx},\qquad
2+V=\frac{L(1+qx)^2}{2qx}.
$$

因此
$$
q^{-k}c_k=\frac{2q}L(2-\mathbf1_{k=0})C_k,\quad
C_k=\int_0^1\frac{x^k\,dx}{(1+qx)\sqrt{(1-x)(1-q^2x)}} .
$$
剥离 $(1-x)^{-1/2}$ 后 $x^j$ 系数为
$(-q)^j\sum_{r=0}^j(-q)^r\binom{2r}r/4^r$。括号是递减交错级数的部分和，位于 $(0,1]$。保留 $j=0,\ldots,N-1$ 后，积分误差至多 $2q^N/(1-q)$，乘前置因子在后。脚本的 power 终值、Beta 矩初值 2 及比值 $(2k+2)/(2k+3)$ 均对应此式。

**缩放谱权**　记 $P(z)=1/\sqrt{(1-z)(1-q^2z)}=\sum p_j z^j$。积分几何级数并用 $\int_0^\pi (a-c\cos y)^{-1}dy=\pi/\sqrt{a^2-c^2}$，得

$$
1+2\sum_{k\ge1}q^kJ_kz^k
=\frac{L}{2qz}(1-q^2z^2)\{(1+qz)P(z)-1\}.
$$

常数项核验为 $L(1+q)^2/(4q)=1$。记 $v_0=0$、$v_j=p_j+qp_{j-1}$，故正阶 $q^kJ_k=L(v_{k+1}-q^2v_{k-1})/(4q)$。对 $P$ 求导得
$(2k+2)(p_k-p_{k+1})=(1-q^2)p_k+2kq^2(p_{k-1}-p_k)$，$k=0$ 的最后项为零。与代码吻合，差量更新后的 $p_{k+1}$ 虽会拓宽区间，包含性仍由逐步运算保证。

**有向舍入**　整数移位和整除均向负无穷取整，上界用 $-\lfloor-x\rfloor$。乘法四端点取极值，正除数倒数交换端点后取整。开方使用整数平方根检验余数。带符号内积对负系数交换正矩的上下界，累加整型乘积后一次舍入。整数无限精度，最终按 $10^{27}$ 放大再外舍入，对负数格式化在绝对值之前保存符号。

**Euler 常数**　对 $1/x$ 在 $[n,N]$ 施加 Euler–Maclaurin 至 $B_{20}$，再令 $N\to\infty$。由周期 Bernoulli 多项式的余弦级数同号系数，有 $\|\widetilde B_{20}\|_\infty\le |B_{20}|$，积分余项不超过 $|B_{20}|\int_n^\infty x^{-21}dx=|B_{20}|/(20n^{20})$。主项是 $H_n-\log n-1/(2n)+\sum_{j=1}^{10}B_{2j}/(2jn^{2j})$。代码取 $n=1024$，表中十个分数及符号正确，末项和对称余量同时出现成立。

**对数**　缩放使 $1\le z\le2$ 后 $r=(z-1)/(z+1)$ 位于 $[0,1/3]$。64 项后首余幂为 $129$，余量在 $[0,2r^{129}/(129(1-r^2))]$。代码用区间上端，先验证约化后的上下界。因此即便跨 1 也只会安全失败。测试中三种带宽均通过。$R$ 表全是二的幂，bit_length 减一正确。

## 三、独立复算

原 enclose.py 默认只读运行，39 行重算与表一致。新增 audit.py 不导入原脚本，也不使用 R073 的数表。它通过两条独立递推诊断原表。

1. 令 $M_k=C_k+qC_{k+1}$。对 $x^k\sqrt{(1-x)(1-q^2x)}$ 取全导数并积分，得 $kM_{k-1}=(k+1/2)(1+q^2)M_k-(k+1)q^2M_{k+1}$。高端取 Beta 与 Gauss 超几何函数值，从大往小递推。以 $C_N=0$ 启动的截断误差至多 $2q^{N-k}$，另核 $M_0=2\operatorname{atanh}(q)/q$。
2. 直接对 $D=(1-qz)(1+qz)^2P(z)$ 写多项式系数一阶微分方程并按幂提取。$q^kJ_k=L([z^{k+1}]D+q^2\mathbf1_{k=1})/(4q)$ 对 $k\ge1$ 成立。这里无 Legendre 差分。

以 58 和 83 位各算 39 行的权和、去对数权和、常数、一阶系数、二阶缩放残差。195 个数全部严格落在原区间内部。最小离端点距离约 $3.8091\times10^{-30}$，两次精度变化最大差约 $1.4032\times10^{-47}$，详见 audit.json。该复算是浮点诊断，严格保证来自前述区间证明。$R=4096$ 时三带宽缩放残差与极限 $\beta_B$ 尚差 $-1.86\times10^{-6},3.65\times10^{-5},2.95\times10^{-4}$，与 $O_B(1/R)$ 余量不矛盾。

复现时使用 PowerShell 7、单线程，分别从工作树根运行

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '01_基础知识/sampling_manuscript/enclose.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '06_实验与结果/reviews/R099/audit.py'
```
