# R157｜一般有限数组的欠带宽延拓

奇样本的正弦多项式在缺带中心必为零。允许偶分量后，中心值可以非零，最坏代价中的指数项因而增大约 $\sqrt{2\pi t}$ 倍。按 [R167 独立审查](../R167/README.md) 返修后，最坏首项不变，补入了复相位取等判据。[修订记录](REVISION.md) 保留异议、旧行号和复编核对。

## 最坏代价

在整数点 $-R,\ldots,R$ 插值，分布谱支撑在 $[-B,B]$，$0<B<\pi$。对任意有限实或复数组 $d$，$m(d)$ 是所有插值函数的全实轴一致范数下确界。$M$ 在样本最大模不超过 1 的单位球上取 $m(d)$ 的上确界。$N$ 是事先固定线性右逆的算子范数下确界，复数域要求复线性。以下沿 $R\to\infty,\ \delta=\pi-B\to0^+,\ t=R\delta\to\infty$，记 $\ell=\log\log R$、$E=\tan^{-2R}(B/4)$、$P=(2/\pi)\log R$。

| 实或复样本 | $M$ 与 $N$ 的共同首项，相对误差趋零 | 两项相等时的 $t$，误差 $o(1)$ |
|---|---|---|
| 任意、或限制为偶样本 | $\max\{(2/\pi)\log R,\ E/\sqrt{2\pi t}\}$ | $\ell+\frac12\log\ell+\frac12\log(8/\pi)$ |
| 限制为奇样本 | $\max\{(2/\pi)\log R,\ E/(2\pi t)\}$ | $\ell+\log\ell+\log4$ |

- [定理与量词](main.tex#L34-L88)。在 $|x|\le R(1+1/\log R)$ 上归一驻相项一致趋零，区外基数和为 $o(P)$。两区取最大值，仅有 $t/\ell\to1$ 还不能判断谁占优。
- [同时见证两项的偶数组](main.tex#L420-L454)。纯交替 $(-1)^n$ 的逐数组代价始终等价于 $X=E/\sqrt{2\pi t}$，当 $X=o(\log R)$ 时会漏掉对数峰。只把远离中心的一段样本和它的镜像翻号，便能同时见证两项下界。
- 指数用 $\lambda=\log(E)/R=\delta+\delta^3/24+O(\delta^5)$。在过渡带可把 $E$ 换成 $e^t$。若 $\delta=R^{-1/3}$，这个替换已漏掉趋于 $e^{1/24}$ 的因子。

## 指定数组究竟要付多少

仍取上述移动带宽极限和单位球。数组可随 $R$ 变化。取 $w=\sqrt{2\sin(\delta/2)/R}$，$p_n=w\exp(-(nw)^2/2)/\sqrt{2\pi}$，所有和限于 $|n|\le R$。令

$$
\mathcal A=\sum p_n(-1)^n d_n,\qquad
\mathcal B=-\sum (nw)p_n(-1)^n d_n,\qquad S=X/\sqrt t .
$$

1. 当 $X/P\to\infty$，$m(d)$ 和同一个线性算子的输出范数除以 $X$ 后，都在整个实复单位球上一致等于 $|\mathcal A|+o(1)$。渐近最坏等价于中心高斯权下去交替后的样本趋向同一单位相位。
2. 当 $S/P\to\infty$ 且 $\sqrt t\,\mathcal A\to0$，二者除以 $S$ 后都等于 $|\mathcal B|/2+o(1)$。同样在 $S/P\to\infty$ 下，若 $\mathcal B\to0$ 且 $\sqrt t\,|\mathcal A|$ 有界，[式 (18)–(19)](main.tex#L466-L492) 给出 $\sqrt t\,|\mathcal A|+o(1)$。两项都趋零时只得到 $o(S)$。
3. **实数组。** 当 $S/P\to\infty$，$\sqrt t\,|\mathcal A|\to A$、$|\mathcal B|/2\to D$ 均有限，[逐数组极限](main.tex#L456-L541) 为 $m(d)/S\to M_0=(A+\sqrt{A^2+4D^2})/2$。只需模长收敛，正负号可变。
4. **复数组。** 当 $S/P\to\infty$，$\sqrt t\,\mathcal A\to\alpha$、$\mathcal B/2\to\beta$ 均为有限复极限，[逐数组极限](complex.tex#L1-L19) 为 $m(d)/S\to\mathcal K$。它等于满足 $F(0)=\beta,\ F'(0)=\alpha$ 的复多项式中 $\max_{|v|=1}(|F(v)|+|F(\bar v)|)/2$ 的下确界，另有多项式对偶下界可逐步夹逼。

**何时只看模长就够了。** 在第 4 项条件下，取 $A=|\alpha|,\ D=|\beta|$。若有一项为零，$\mathcal K=M_0$。两项均非零时，[取等的充要条件](complex.tex#L130-L182) 是 $\alpha/\beta\in\mathbb R$。其他固定相位严格更小。[直角示例](complex.tex#L184-L195) 的 $\sqrt2 D$ 是上界，尚未求出该例的精确值。

**适用边界。** 第 3、4 项只保证逐数组最优值。未证明所有混合比例共享同一最优算子。仅有 $X/P\to\infty$ 不够，[中心清零的偶数组](main.tex#L543-L549) 两个模态极限均为零，仍可有 $m(d)/S\to1/\sqrt{2\pi}$。

## 复核入口

| 要排查的风险 | 证明位置 |
|---|---|
| 把实部误施加到复数据、合并奇偶后重复计算基数和 | [正向公式](main.tex#L90-L139) |
| 真实相位不能在指数中先取极限、驻点逃向端点 | [二进分段与驻相](main.tex#L140-L210) |
| 偶零频重复计数、缩放误差淹没第二项 | [精确宽度与系数绝对和](main.tex#L211-L259) |
| 闭谱端点分布、只测纯交替会丢掉的信息 | [反向检验和逐数组分子](main.tex#L261-L325) |
| 两个半轴的半因子与检验函数可逼近性 | [分母和常数](main.tex#L326-L418) |
| 复系数的共轭方向与相位取等 | [复对偶、延拓与检验](complex.tex#L22-L128) · [R167 的原证明](../R167/PHASE.md#L59-L88) |
| $R\to\infty,\ 0<\delta_0\le\delta<\pi$，允许 $B\to0^+$ | [固定缺口的阶与障碍](main.tex#L553-L628) |

最后一种情形仍有 $M\sim N\sim m(((-1)^n)_n)\asymp E/\sqrt R$，且逐数组除以纯交替代价后的主项仍为 $|\mathcal A|$。此处没有求出绝对前因子。不含 $B=0$。若局部频率 $0<\xi<B/3$，单位球允许 $(9\cos(\xi x)-\cos(3\xi x))/8$，与基波配对的周期均值为 $9/16$，足以否决处处按 $1/2$ 估计的证明步骤。

## 前置、证据与限制

- [范围记录](PLAN.md)对应基线 `87237d9`。前置 `R120/edge.tex` 的 Git blob 为 `4bc403aa4c22edd46222e99ce6105f22a9841279`。使用其[对象与奇类基准](../R120/edge.tex#L4-L31)、[频率换元与正弦延拓](../R120/edge.tex#L43-L112)、[振荡、缩放与包络](../R120/edge.tex#L114-L307)、[反向核和载波估计](../R120/edge.tex#L309-L546)、[两点差、调和和及尾项](../R120/edge.tex#L555-L593)。未改前置文件，也未开展查新或重做固定次临界比例的精细增量。
- R167 提供[上界分区和反例](../R167/MAIN.md)、[零模下界与相位判据](../R167/PHASE.md)。这是一维数学模型的内部审查，未核实优先权，不作实景推断。
- [修订记录](REVISION.md) 列出双遍编译和 12 页渲染检查。`check.ps1` 保留原版正反载波及旧直角扰动的有限代数抽查。它不验证渐近极限或新增取等判据。

从仓库根目录用 PowerShell 7 运行。临时目录只存放两份等字节的源文件副本和生成物。

```powershell
$src = '06_实验与结果/reviews/R157'
& "$src/check.ps1"
$out = Join-Path (Get-Location) ('local/R157-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
foreach ($name in 'main.tex','complex.tex') {
    Copy-Item -LiteralPath "$src/$name" -Destination $out
    if ((Get-FileHash "$src/$name").Hash -ne (Get-FileHash "$out/$name").Hash) { throw '副本不符' }
}
Push-Location -LiteralPath $out
try {
    foreach ($pass in 1..2) {
        xelatex -no-shell-escape -recorder -interaction=nonstopmode -halt-on-error -file-line-error main.tex
        if ($LASTEXITCODE -ne 0) { throw 'XeLaTeX 未成功' }
    }
    Select-String -LiteralPath main.log -Pattern 'Warning:|Missing character|Overfull|Underfull|Undefined|Rerun to get|Output written'
    pdftoppm -r 108 -png main.pdf page
    if ($LASTEXITCODE -ne 0) { throw 'PDF 渲染未成功' }
    Get-ChildItem -Filter 'page-*.png'
} finally { Pop-Location }
```
