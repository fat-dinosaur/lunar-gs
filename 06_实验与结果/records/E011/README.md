# E011　双景模糊成像下，有根据地更新一部分高度

**在给定成像与误差范围的合成盲测中，64 组强纹理坑丘全部通过两个预定检验。** 多尺度保护把这部分格点的平均绝对误差从 0.310 m 降至 0.219 m，22.34% 的格点发生移动。全部 512 景的 557,568 格中没有一格比初值更差。未保护的高斯在强纹理下平均更准，但有 10,352 格变差。保护的代价是放弃包括若干正确更新在内的大量动作。

[试验登记](../../protocols/E011_实施.md) · [保护算法](../../../05_算法代码/guarded_gs/README.md) · [核验链](../../replication/E011/README.md) · [逐组判据](tests.csv) · [逐景](trials.csv) · [全分层](aggregate.csv) · [机器摘要](summary.json) · [事后移除高斯](../../replication/E011_boundary/README.md)

![64 组双景改善量、移动范围、平均误差与局部损伤](../../figures/guard.png)

[图表代码](../../figures/plot_guard.py)。图 a 的两种符号共享同一组序，虚线是两项平均误差门槛。图 b 顶部横线为 64 组坑丘平均移动率的全距，菱形为均值，8% 门槛只用在配对后。图 c 和 d 共享全部强纹理格点，图 d 横轴为比例，数字标注格数。

**独立重跑。** [R037](../../reviews/R037/README.md) 重新生成 512 景，全部预测匹配，五个评分文件逐字节相同。同时，已知生成族时仅从初值也可通过 H1。去掉高斯的直接投影通过 H1 与 H2，原保护图有 26 条沿行边超过真地形坡限。逐点误差受保护不足以保证输出满足整幅形貌约束。[模型失配反例](../../../05_算法代码/mismatch_guard/README.md)还展示了错误授权的风险。

## 先看同一分母的代价

下表合并每组的强对比坑与丘，两者等权。共 128 景，每景 1,089 格。原高斯与各截步都面对同样的两幅图和同一初值。仅将真值用于生成、授权非空和最后计分。

|方法|高程 MAE (m)|中心高差误差 (m)|移动率|严格变差格数|最大损伤 (m)|
|---|---:|---:|---:|---:|---:|
|初值|0.3096|1.2500|0|0|0|
|原高斯|0.0967|0.1955|76.86%|10,352|0.2733|
|固定半步|0.1914|0.7227|76.86%|7,267|0.1367|
|宽亮度界|0.3096|1.2500|0|0|0|
|单箱保护|0.2719|0.9215|12.46%|0|0|
|多尺度保护|0.2187|0.5546|22.34%|0|0|

对每组分别合并坑与丘。H1 要求相对初值改善至少 0.025 m 且移动率至少 8%，观测到的最小改善和最小移动率为 0.07235 m、19.01%。H2 要求相对单箱至少改善 0.005 m，最小改善 0.03223 m。两项都达到 64/64，超过最低 41 组。按固定生成分布、各组独立且单组通过概率至多一半的零假设，各自单侧精确概率为 $2^{-64}$，Bonferroni 调整后均为 $1.0842\times10^{-19}$。样本量是 64 个随机组。同一地形的多个纹理、格点和两视图均没有另算独立样本。

中等对比坑的移动率为 10.37%。弱纹理、恒灰、初值完全正确的背景和同像异高的两种世界均未动。在预先规定的八景等权混合下，未保护的高斯有 156,552 格变差，最坏增加 2.1385 m，其 MAE 为 0.5946 m，MSE 为 1.3938 m²。保护后的 MAE 为 0.6698 m，MSE 为 1.0976 m²。均值、平方损失和最坏单格的排名不同。这个混合比例由实验设计决定，不代表自然频率。

## 证据边界

两幅人工图由同一固定材料投影而成。只在一维行内推导，沿行坡限 1/4、投影系数 ±1/2、每景未知定移不超过 1/16 m、1 m 探测箱、已知箱后卷积 (1,6,1)/8、每箱总误差不超过一码。生成器以整数切分投影，逐格复核真高落在区间并集、真实箱均值包含与动作方向。见 [R035](../../reviews/R035/README.md) 对半码舍入、类型、外包非空和授权的检查。正确性取决于有一个满足全部前提的真实场景。仅凭外包非空不能签发保护。

**结果没有证明高斯是这个收益的必要条件。** [后验消融](../../replication/E011_boundary/README.md)证明在不越过可能真值的规则下，直接取边界在每格上至少和原截步一样好。允许在另一侧等距离以内还能改进最坏绝对损失，但各个格点的相对优劣会变化。没有把这些新算法补进已完成的确认检验。

## 重放

快速复算可用 py312 执行 `tools/lunar.py reproduce E011`。该命令从公开种子重建全部输入，并从已公布的逐景分数重算检验与汇总。若要从头训练并重算逐格安全性，使用下面的完整步骤。

从项目根运行。完整流程采用 CPU 单线程，工作目录使用一个新路径。本次使用 Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1、PyTorch 2.2.2 CPU。采用不同浮点库如有偏差应单列。正式封存顺序为 [先冻结程序](https://github.com/fat-dinosaur/lunar-gs/commit/3fa76711aa5e45ca213ed82cb4418ca2e411c65e)、[承诺唯一抽取](https://github.com/fat-dinosaur/lunar-gs/commit/7c856437a06b69dbdb0476ad54aed5be65b277d1)、[锁定输入](https://github.com/fat-dinosaur/lunar-gs/commit/1b5f2664ca150f715a6b726596253d1b38c0dc9f)、[锁定预测](https://github.com/fat-dinosaur/lunar-gs/commit/4b7d6e0c3d2f5dca4ab61424e31a65182ef4515c)、[评分和公开合成种子](https://github.com/fat-dinosaur/lunar-gs/commit/9ec27585de8f9849b3aa02c8c9523dd1c5bf60a5)。隔离依据本机分阶段执行和远端提交顺序，没有外部托管。只用公开种子重放，不再抽取。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '06_实验与结果/replication/E011'
$r = '06_实验与结果/records/E011'
$b = 'local/replay_E011_formal'
$i = 'be1e0b62ac0721e40e3d06fd6f0923ad62ea92fd5681c5814d198759ed5bec3f'
$o = 'cdc5e72961120f3e66917d81281a2f3087f79d8f4e604785a7c3dec517dbd17c'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
& $conda run --no-capture-output -n py312 python -B "$d/generate11.py" rebuild $b --seed-hex "$r/seed.hex"
if ($LASTEXITCODE) { throw 'inputs' }
foreach ($step in 'predict','seal') {
    & $conda run --no-capture-output -n py312 python -B "$d/predict11.py" $step $i "$b/public" "$b/package"
    if ($LASTEXITCODE) { throw $step }
}
& $conda run --no-capture-output -n py312 python -B "$d/score11.py" $b $i $o --seed-hex "$r/seed.hex"
if ($LASTEXITCODE) { throw 'score' }
foreach ($name in 'trials.csv','aggregate.csv','tests.csv','seed.hex','summary.json') {
    if ((Get-FileHash "$r/$name").Hash -ne (Get-FileHash "$b/report/$name").Hash) { throw $name }
}
```
