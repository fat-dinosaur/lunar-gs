# R140　复核方法与字段

对应[总报告](README.md)、[审计口径](PLAN.md)、[开发协议](../../protocols/E029_开发.md)和[原反演计划](../../../05_算法代码/pit_inverse/PLAN.md)。A 期组 0 用于调试，组 1–7 也属开发组。这里复算固定输出，不复演生成和拟合流程。

## 1　来源与配对

固定版本 `45d6a55d13ece6486bd35a421b1873101a97dfc3`。运行时 [source.py](source.py) 只读下列三份外部文件。相关算法源码另作静态对照。

| 文件 | SHA-256 |
|---|---|
| [A.csv](../../records/E029/A.csv) | `419cadf216994ff19cdbef2f879d7a021fa262a7a3f26fa29335f953c5de44e8` |
| [A.json](../../records/E029/A.json) | `c8155a00117f958f7f5a1fcc8c016e764efa5d6df8a5f369807d1b368e09453f` |
| [model.py](../../../05_算法代码/pit_forward/model.py) | `ca13dc9c0b15e50d12a86f20c5b51f6bbdaf10dd0f183fa76b643f6c4b522b61` |

核对表头、字节摘要、物理行号和精确键集。原 [run.py](../../../05_算法代码/pit_inverse/run.py) 按组写 LF，原 [collect.py](../../../05_算法代码/pit_inverse/collect.py) 按组顺序合并。以原表头加每组连续数据行重建 8 个分片，逐一核对 A.json 的摘要，全部相等。未读取分片原件。文件行号从 1 开始，标题占第 1 行。

条件键为 `group/law/rotate/noise/world`，再加 `variant/method` 唯一定位一行。每组的条件数为 $2\times2\times2\times3=24$。原主表 8 组 × 24 条件 × 8 法共 1,536 行。前四组另有低正则、高正则、反射律互换及 3×3 输入四个变式，共 3,072 行。合计 4,608 行，无删行。每个条件的不同方法及相同 `sub` 的变式必须具有相同 `image_sha`。按条件与 `sub` 有 288 个位置，其中不同摘要共 192 个。相同摘要表示原记录声明的输入字节相同。没有从原像素重算摘要。

`rotate=0` 为近同光，`rotate=1` 仅第二景太阳按协议转 +85°。`noise` 是无量纲读出噪声标准差。同组共享地形参数、基础纹理及基础噪声，[模拟接口](../../../05_算法代码/pit_forward/API.md) 说明 M 的反照率设计与平地真值。不同太阳条件的第一景也共享。没有将组内任意一维当作独立重复。重复条件都进入约定的等权平均，不能按影像摘要去重后再改变世界权重。

## 2　真值与误差

按 [model.py](../../../05_算法代码/pit_forward/model.py) 的 `_rng` 和 `truth`，每个组 g 独立创建 `PCG64([29,g,stream])`。取 `random_raw` 的 64 位字 r，$U=(r\mathbin{\mathrm{div}}2^{11})2^{-53}$。用 binary64 顺序计算 $a+(b-a)U$。分流 0 的前三个字依次给 $w\in[4,7)$ m、$c_x,c_y\in[-1,1)$ m，分流 1 的第一个字给 P 的 $d\in[0.8,2.4)$ m。M、F 的 $d=0$。另从相同种子走 NumPy `Generator.uniform`，32 个数逐项一致。两条路径共用 PCG64 引擎，未声称重新实现其状态转移。见 [inputs.json](inputs.json) 中逐组高 53 位、真深及十六进表示。只在评分时使用这些数，不调用项目真值模块或图像程序。

[fit.py](../../../05_算法代码/pit_inverse/fit.py) 搜索 $k=0,\ldots,32$，$d_k=-1+k/8$ m。赢家由离散 `loss` 选择，平手取小索引。左邻、赢家和右邻损失依次为 $u,v,w$ 时，若为内点且 $u+w-2v>0$，按

$$
 \hat d=d_k+\tfrac18\operatorname{clip}\left(\frac{u-w}{2(u+w-2v)},-\tfrac12,\tfrac12\right)
$$

细化，其他情况取 $d_k$。检查内点位移绝对值不超过 0.0625 m，端点索引、深度和 `edge` 严格一致。`zero` 不参与搜索。`curve_sha` 只能查格式与应复用的记录，缺少曲线正文，不能证明最优索引和具体细化量正确。

令 $e=\hat d-d$，正误差表示报得更深。对照 c 的增益为 $|e_c|-|e_T|$，变式 v 的代价为 $|e_v|-|e_{\rm base}|$。两种量的有利方向相反。各组同一层的条件数相等，汇总前检查分组均值等权与条件平均一致。三元组差分误差为 $|e_P-e_M|, |e_P-e_F|, |e_M-e_F|$。这会抵消共同偏移，需与三个绝对项同读。`P_above_both` 比的是预测深度的大小，不是误差或绝对值大小。

因 $z=-d\exp(-((x-c_x)^2+(y-c_y)^2)/(2w^2))$，已知剖面下，任一固定格网的高程 MAE 等于 $|e|$ 乘该组指数因子的格网均值，径向差也等于 $|e|$ 乘相应因子差的绝对值。它们不能算成额外独立证据。跨组倍数可以不同，本报告未另选整图权重或定义新坑缘。读数为中心深度，不是单个像素的自由高程估计。

## 3　拟合、支持与反例

- [optics.py](../../../05_算法代码/pit_inverse/optics.py) 对六个拟合模型每景采用原生中心 40×40，两个视图共 3,200 个无量纲亮度。四个子点各偏移 ±0.25 像素，按 2×2 盒平均。`corr` 另在中心 ±10 m 的 41×41 地图位置插值并归一比较，无相同意义的 SSE。`zero` 和 `corr` 的缺省字段不补零。
- H 用逐子点求交和双线性基，S 与 T 用地面标准差 0.55 m、截断 4 倍标准差的投影高斯，先对子点归一。S 的每个元在中心取反射，T 以切平面逆像加高度差修正后取法向。`ray_light` 用逐子点交会法向保留高斯权。控制项 `*_geom` 使用水平面反射。H 与 T 的对比同时涉及插值基与反射位置。S 与 T 则保留同一高斯权重，适合评价该表内法向处理的差别。
- 每法各自拟合 $41^2=1681$ 个自由系数，`loss` 等于 `sse` 加 `reg` 乘一阶差分平方和。候选间相同正则数值不保证不同算子的有效收缩相同。`out` 是全体系数落在 [0,1] 外的比例。以最邻近整数恢复个数再查除以 1681 后精确还原原 binary64 比例。`normal` 是正规方程残差的无穷范数除以右端无穷范数与 1 的较大者。只检查 $0\le\mathrm{normal}<2\times10^{-10}$ 及 $0\le\mathrm{sse}\le\mathrm{loss}$，没有条件数。三者与 `loss` 均取自离散赢家，`normal` 不是表面法向误差。
- 档案十进文本按有理数解析，PCG64 真深按 binary64 精确分数使用，汇总按最近偶数保留 15 位小数。原行字段和极小残差用可往返浮点表示。输运相对两对照的 SSE 高低、配对深度胜负及 $10^{-12}$ 筛选另按恢复的 binary64 值逐对重查，符号与筛选结果相同。筛选仅用来展示极小差异的影响，没有给每个浮点求解步骤建立误差界。

## 4　输出与自检

CSV 的误差、增益、代价和位移均为 **m**。汇报表另换算为 mm。`0-7` 为主表，`1-7` 排除调试组，`0-3` 为同键敏感性批。各范围重叠，不能相加。`layer` 中 `r` 和 `n` 分别指旋转开关和噪声。`NA` 表示不适用。

| 产物 | 行数 | 读法 |
|---|---:|---|
| [methods.csv](methods.csv) | 224 | 每法每世界与等权合计。`signed` 为平均有符号误差，`negative/positive` 数误差符号，`line` 指最大绝对误差首行，`left/right` 数边界 |
| [effects.csv](effects.csv) | 380 | T 相对 S、H 的分层增益。`pair_*` 数条件对，`group_*` 先在组内平均 |
| [groups.csv](groups.csv) | 224 | 每组增益、删除该组后其余组的均值及严格反号标记 |
| [worlds.csv](worlds.csv) | 72 | 同条件三世界对比。`mean_max3` 为先取三个绝对误差的最大值再平均 |
| [sensitivity.csv](sensitivity.csv) | 216 | 同组同条件的变式代价，`cost_no0` 限组 1–3。`worse_zero` 数输给恒报零者 |
| [sse.csv](sse.csv) | 56 | `clear_and_worse` 要求 T 的 SSE 比对照低超过 $10^{-12}$ 且细化更差。`plus_loss_win`、`plus_grid_loss` 分别再要求损失差超过该量级、离散测深更差。`all_four` 同时满足 |
| [examples.csv](examples.csv) | 85 | 主表 `clear_and_worse` 全部记录，`both_loss` 表示两种深度误差都更大 |
| [inputs.json](inputs.json) | — | 真值、摘要、复用、触边和输出表摘要。`group_files_verified` 表示以原表重建并核对分片摘要的数量 |

从当前工作树根目录在 PowerShell 7 顺序运行。只需标准库与 NumPy，单线程。默认只读复核。`score.py --create` 仅在所有产物均不存在时允许首次创建。

```powershell
$pkg = '06_实验与结果/reviews/R140'
$condaExe = 'D:\conda\miniconda3\Scripts\conda.exe'
foreach ($file in 'score.py','test_audit.py') {
    & $condaExe run --no-capture-output -n py312 python -I -B -X utf8 -W error "$pkg/$file"
    if ($LASTEXITCODE) { throw $file }
}
```

[九组自检](test_audit.py) 包括分片重排、重键与缺行、非有限及错列、端点与半格、以影像摘要加旋转标签独立配对、反例定位、平地输入复用、固定格点分解、报告表格抄录及输出重放。两个只读复核分别核算配对及敏感性，主要结果相符。没有将代码静态检查当作端到端程序重演。
