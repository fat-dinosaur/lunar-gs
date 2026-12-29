# R282　完整矩形的临界预算能否经受加密

**内部数学复核意见**　冻结正文 `ce45ad4d` 的 TRACE、LOWER、UPPER、FAST、SIZE 均未发现改变主结论的错误。建议保留临界定理，补明两个范围条件，改掉一句可能误读的原点断言。详见 [逐行核验与问题等级](AUDIT.md)。

## 判定

按 [R250](../R250/METRIC.md) 的条件模型，旧值、真值和共享动作在完整整数格上各自有正仿射逆深，逐地址、逐世界的平方损害至多 $\tau^2$。以最坏绝对轴深误差衡量，独立半径 $r>0$，共享半径 $R$。记 $\theta=\tau/r$，$\kappa$ 为旧值与全部真值的**联合**深度盒之比，$m,n$ 为横纵步数。结论兼容额外要求动作也在该盒。

$$
 J=1+\frac1{7+4\sqrt2}=1.07900857355927\ldots
$$

| 问题 | 复核结果 |
|---|---|
| 正整数 $m,n$ 均固定 | $\theta\ge1$ 时 $R/r$ 有只依赖该格的上界。固定 $0\le\theta<1$ 可达 $\kappa^2$ 阶。[反例](LOWER.md) · [上界](UPPER.md) |
| 任意满矩形，固定 $1\le\theta<J$ | 三列加密可以发散，甚至能把实际 $\kappa$ 固定为任一预给的 $K>1+\sqrt2$。不代表每个 $K>1$ 都能发散。[小盒比](ENDPOINT.md) |
| 任意满矩形，$\theta=J$ | 联合盒比固定时统一有界。允许其增长则有细长满格达到线性 $\kappa$ 阶，方格达到平方根阶。仅限制真值盒不能替代限制联合盒。 |
| $\theta=J+\eta<2$，$\eta\ge0$ | 在 $\kappa\le K,\ \max(m,n)\le L$ 下，足够大 $K,L$ 时，最坏倍率在矩形类为 $\asymp\min(K,\sqrt L,1/\eta)$，方格类为 $\asymp\min(\sqrt K,\sqrt L,1/\eta)$。$\eta=0$ 取末项无穷。若 $\eta$ 可任意接近零，不能只用“高于临界”推出统一常数。[边长复核](SIZE_CHECK.md) |

**三项额外证据。**

1. 发散的正方形序列有必要条件。令 $N=m=n$，只对真值统计远近比 $\kappa_{\rm 真}$。若 $\theta\ge J$ 且 $R/r\to\infty$，则 $\liminf\kappa_{\rm 真}/N\ge1/\sqrt2$。方格构造达到该比例。这个常数只刻画几何限制。[切触证明](SIZE_CHECK.md)
2. 原报下界通过独立分数核算。21 组三列和 21 组方格分别用同一个末行角点下界与可行平面给最优值夹逼。$N=1118,\theta=J$ 时，方格 $R/r$ 在 $[22.629314693,22.629314694]$，原报 10.55 是有效下界。另有 7 个方格的局部强条件失败，用实际平方损害逐项核实后通过。[有限证据和反例](FINITE.md)
3. 若预算比固定低于 $J$，只增加一轴与两轴同时增加不能混用。[等距和连续界](LINE.md) 给出连续域的严格余量。在固定联合盒比下，若两个步数都趋于无穷，则至少对固定 $\theta>1.078$ 可排除发散。若盒比不固定，三列构造可向横向补齐成完整正方形。[整列验算](LOWER.md)

**建议修改。** FAST 第 11 行把“所有原点值”限定为真值和所选动作，旧逆深可以完全不同。摘要同时保留“联合盒”和“固定预算比”的限定，特别写清 $N$ 是步数而非地址数。没有核查未冻结修订、先行文献、连续面全部地址、影像生成或实测表现。

## 审查顺序与重现

- [首次登记](PLAN.md) 说明可见信息。第一阶段基线 `02ab5f46`，对照前已有两名只读反方独立消息，其中一位在主审写登记前已回报部分提纲要点。主审的推导与实例截至 `4174a591` 固定，随后才读完整正文。首次两名分别审反例和上界，均为 Ultra。
- 新增边长问题先读 `SIZE_PLAN.md`，保留 [首轮思路和失败](SIZE_INDEPENDENT.md) 与 [读后补证](SIZE_CHECK.md)。一般网格反方用 Max 提出连续界和行列式简证，方格反方用 Ultra 给出尖锐必要条件，主审复推并核算有限例。四名只读协作者均已完成，没有将相互一致当作证明。
- [examples.py](examples.py) 对应 [首次记录](examples.json)。[frozen.py](frozen.py) 对应 [追加记录](frozen.json)，通过 Git 从固定提交读取两张公开数表，需要本地已有该对象。所有数值检查只用标准库有理数和整数根。下列 PowerShell 7 命令从仓库根执行。

```powershell
$r='06_实验与结果/reviews/R282'
$py='D:\conda\miniconda3\Scripts\conda.exe'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
foreach ($name in 'examples','frozen') {
    $out=& $py run --no-capture-output -n py312 python -B -I -S "$r/$name.py"
    if ($LASTEXITCODE) { throw "$name failed" }
    $expected=(Get-Content -Raw "$r/$name.json").Replace("`r`n","`n").TrimEnd()
    if (($out -join "`n") -cne $expected) { throw "$name changed" }
}
git -c core.quotepath=false ls-tree -r --name-only ce45ad4d -- 06_实验与结果/reviews/R274
git show 'ce45ad4d:06_实验与结果/reviews/R274/SIZE.md'
```
