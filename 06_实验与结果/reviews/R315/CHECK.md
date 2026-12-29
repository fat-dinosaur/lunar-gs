# R315　复算说明与最少改写证书

[问题与结论](README.md) · [先登记的判据](PLAN.md) · [原计分规则](../../protocols/E059_同位互补.md)

## 输入与执行

登记提交 `636ae978`，工作基线 `63e62b35`。本次不读作者成绩或评分实现。[source.py](source.py) 用 E059 的 `settings.json`、`predictions.json`、分站清单与 18 份 NPZ，POLAR 的 `eval` 参考与 `run/predictions` 原解及两份对应清单，[R278](../R278/terrain278.py) 的分区函数和两份公开顶点。清单只用于元数据及散列。所读文件与 SHA-256 见 [sources.csv](sources.csv)。原协议按 LF 文本核对。输入归档保持原位，不发布密集数组。持有相同授权副本者可按两个根目录传参，无须读取照片。

在本目录执行。`$env:CONDA_EXE` 指向已配置的 conda 可执行文件，`$env:E59_RUN` 指向 T11 的 E059 run，`$env:POLAR_T11` 指向含 eval 与 run 的 T11 根。公开的合成反例、穷举与组表核验只需运行第一条 Python 命令。运行全量时输出目录必须为空或尚未存在。

```powershell
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $env:CONDA_EXE run --no-capture-output -n py312 python -I -B -X utf8 -W error test_review.py
if ($LASTEXITCODE -ne 0) { throw 'test' }
$outDir = '../../../local/R315/reproduce'
& $env:CONDA_EXE run --no-capture-output -n py312 python -I -B -X utf8 -W error run.py --e59 $env:E59_RUN --polar $env:POLAR_T11 --out $outDir
if ($LASTEXITCODE -ne 0) { throw 'replay' }
$tables = Get-ChildItem -LiteralPath . -File -Filter '*.csv'
if ($tables.Count -ne 15) { throw 'tables' }
foreach ($file in $tables) {
    $other = Join-Path $outDir $file.Name
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath $other).Hash) {
        throw $file.Name
    }
}
```

实测 Python 3.12.13、NumPy 1.26.4，单进程单线程，末次复算 Python 峰值工作集约 230.2 MiB，主体约 6 秒。15 张 CSV 重算字节一致，16 项单元与组表检查通过。独立只读复核另算双 T 和全 Q 的 D、P、DP、DPH，八组原分母及并集超米数一致，等权原细 MAE 在 $10^{-8}$ mm 内。该复核没有独立重做完整改写预算。预算的排序另用下述不依赖堆顺序的对偶式检查。

### 坐标与缺失

- 条带标签是 80、272、464、656、848、1040，实际读取各自 `[top+16,top+80)` 行、全宽 1936 列。验证 36 份各灯视差切片逐值含 NaN 一致，并核 Q 上参考视差等于 `fb/depth_m`。存档每灯视差是二进制整数的 1/16 px 倍数，按双精度换算原解轴深。原始单精度轴深与换算值在这些有效记录上最大差 0.000682 mm，分层改变 0 条。详见 [strips.csv](strips.csv)。
- `d0,p0` 对应 30°，`d1,p1` 对应 270°。M、F、H 数组均为视差。两份 p 与各自 d 缺失一致，单有处 M 与该灯 p 逐值一致。M、F、H 在并集完整。无效动作不参与最近比较，完全无原解不计入并集。没有把 H 新增位置当原有起点。
- [ceiling.py](ceiling.py) 和 [tables.py](tables.py) 按条带累计。`own_` 按起点答，各灯只用自身给出的候选，H 对双方开放。`inter_DPH` 强制两起点都许可，单有处无第二项限制。`DPH_only_both` 只在双有处加 H。`..._px` 以视差距离选。`..._atmost1` 允许至多一个已存在的起点和输出相差 >1 px。`..._one_edit` 限至多一个已存在的起点视差数值改变。`loc` 的单位是 px。按顺序取首个达到最小值的动作，主离散池次序为 d0、d1、p0、p1、H、M、F。所有地址和灯位覆盖计数均锁定。在一维正视差闭区间内若参考可达，连续动作直接给参考深度，避免倒数往返舍入。
- [主表](ceiling.csv) 的 `gt1` 是所有起点的新超米数。`old_gt1_still` 是原超米中仍超米的条数，`fine_gt1` 是原细层转入超米的条数。`fine_mean_mm` 六对等权。`delta_PC_mm` 是相对 PC 的六对平均差，`worst_PC_mm` 与 `worst_D_mm` 分别是相对 PC 和原解的最大单对差。`edited`、`jump_gt1px` 对各灯记录计数，`both_jumped`、`violates_*_fine` 对地址去重。双答的并集和联合门留空。[逐对](pairs.csv) 和 [逐站](stations.csv) 可独立重组。
- [反例](examples.csv) 以绝对恶化最大、再按站和地址顺序挑选。坐标为左图零基，`z` 单位 m，`ref` 与动作单位 px。第一例 a、b 是同一点，第二例 b 在 a 右方 4 px。高差误差是带符号残差之差的绝对值。[limits.csv](limits.csv) 的 `recover_*` 指原 D 最近仍超米、扩至 DPH 后有救的地址。[source_gain.csv](source_gain.csv) 另给 DP 增到 DPH 的净增量。

## 为什么最少改写数可直接验证

以下只用双 T。令 $e_i^0$ 为 M 的绝对误差，$e_i^*$ 是 M 与本次池合并后的最小误差，$\Delta_i=e_i^0-e_i^*\ge0$。同址处任何一次改写都能用最近点代替，并使所有主门弱改善。故改 M 的问题只需选择地址子集。把一个输出改成另一个同误差值对目标无助，最小改数不计这种改动。

### 原细层必要改数

对第 $j$ 对原细层 $S_j$，记 $n_j=|S_j|$，$L=\operatorname{lcm}(n_1,\ldots,n_6)$，$U=2^{54}$。每个轴深绝对误差先按二进制双精度求得，程序检查乘 $U$ 后都能无损转为整数。仅这个误差数组上的排序、求和、阈值判断是整数精确的。没有宣称真实标定无误或把浮点除法解释成精确物理量。

给地址权重和均值改善的整数分子

$$
w_i=\sum_{j:i\in S_j} L/n_j,\qquad g_i=w_i U\Delta_i,\qquad T=6UL.
$$

同址若两次入细层，两个不同分母的权重都要加。令 $G$ 为把每对 M 减该灯 PC 的细层误差和换到公分母 $T$ 后的整数分子。六对均值门等价于

$$
10^4\sum_{i\in J}g_i\ \ge\ 10^4G-T.
$$

右边减一份 $T$ 来自 $0.1$ mm 等于 $10^{-4}$ m。按站和两位细层标记分组，组内权重不变，用整数差降序合并。取首次达到门槛的 $k$。同贡献先取减少重复超米较多者，再取轴深改善大者，仍同则按地址。大整数求和将有符号项拆成高位与低 30 位累加，再以任意精度整数合拢。浮点表格仅作显示。

独立的上界不需要信任排序。任取 $t\ge0$，改至多 $j$ 个地址的收益不超过

$$
jt+\sum_i(g_i-t)_+.
$$

取第 $k$ 大值作 $t$。用整除比较分组统计严格超过、等于及超额和，验证严格超过者少于 $k$，大于等于者至少 $k$。上式对 $j=k-1,k$ 都可取等。[dual.csv](dual.csv) 的 `cut,excess` 代入后乘 $10^4$，分别得到 [proof.csv](proof.csv) 的 `before,after`，满足 `before < target ≤ after`。差额除 `scale_mm` 即 mm。四个池的临界值均无并列。这里的对偶重计和排序共享原误差数组，只检算术。

### 并集门给出的不相交额外下界

需消掉的并集超米数至少是 $b=(B_M-\min(B_F,B_H))_+$。至少一个灯原细的地址记为集合 $S$。其内所有能消掉的并集超米合计上限为 $c$。无论如何选，至少还要在 $S$ 外改 $(b-c)_+$ 个地址。站站都须过时分站取正部再求和。这里可以与上节的 $k$ 相加，因为上节的正贡献全在 $S$ 内。直接把各门最低改数相加通常会重复。

[budget.py](budget.py) 先按上节选满 $k$ 个，再在未入细层的可救超米中按改善量降序补足。明确重算六对各自门、合计门、每个要求的并集门。达到下界且全部通过才标 `exact`。若某站全池最近仍过不了并集则标 `impossible`。仅有下界时 `joint_floor` 不应当作解。`trial_sha256` 对尝试改动的双 T 并集内顺序索引排序后用小端 int64 求散列。地址顺序按站 A、B、C，带从上至下，带内行优先。未发布位置清单。

[stress.py](stress.py) 的硬保护先取所有违反原细层逐点限制的地址。若某条记录已违规，该址必改。DPH 含所有被保护的动作，换最近值同时保护两灯。还缺的并集减错另从未动地址选。用 [hard.csv](hard.csv) 的 `required + extra_tried` 验证合并门。使用 H 的最少次数另以 DP 为底，见 [source_gain.csv](source_gain.csv)。

### 两指标边界的可复算部分

给定改动上限 $K$ 和重复超米至少减少 $b'$ 的要求，把有效改写按能少 0、1、2 条超米分组。各组最大的前 $j$ 个 $g$ 的和记为 $P_a(j)$。枚举第 2 组取 $j_2$ 个，余下可选数 $r$ 为剩余预算与 0、1 两组总长度的较小值。无负收益，可用满 $r$。两组降序合并取前 $r$ 个，若第 1 组个数低于 $b'-2j_2$，就提升到该下限。原因是 $P_0(r-j_1)+P_1(j_1)$ 随 $j_1$ 离散凹，过了无约束最优点只会不增。跳过超过组容量的选择，再加 $P_2(j_2)$ 取最大。同收益优先减少更多超米。这个方法对指定 $K,b'$ 精确，未解任意多指标预算问题。

[frontier.csv](frontier.csv) 给出 DPH 和 DPHF 在若干 $K$ 和可达最大减错的 0、1/4、1/2、3/4、1 倍处的查询，向下取整并去重。可调用 `Frontier.point` 查其它组合，当前留前 20,000 项，超出则拒绝。[test_review.py](test_review.py) 将四个地址的收益各取 0、1、2，减错数各取 0、1、2，枚举 $9^4$ 份输入、5 种预算及 10 种减错下限，与所有子集比较共 328,050 次。案例含并列、空组、零收益和不可达。

## 边界与复核范围

计划所述主判据保持不变。区分三站合并与逐站、只准在双有处增加 H、以任意轴深作改写下限、单有处 H 的最少使用数为读数后的补充诊断。高差只给一个已声明方向的反例，不代替 E059 的全套附加检查。没有检查右眼像元、物理同名性、扫描误差传播、影像侧代码、移位重跑、保留组或部署阈值。所有数值只解释这批固定输出。
