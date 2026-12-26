# R063　E022 双右派生预测的交付前独立审查

**仅完成公开源码核对和人工替身演练。** 未接收或审查正式预测，未接触原影像、内核、测高原包或实际高程，未作准入、批准、占用、交付或判分。[预案](PLAN.md) 提交 `c3200a3`。初稿基线 `e2068af`，随后按 `578bdef` 订正的[实施说明](../../protocols/E022_实施.md)核对，人工候选池五带数为 14、24、22、27、31。实拍分母始终为 364 窗。

[入口](review63.py) · [来源核对](r63release.py) · [锁定对象](release.json) · [门槛复算](r63gate.py) · [全表人工演练](exercise.py) · [演练记录](tests.json) · [两端接线](interfaces.json)

## 一、身份和演算

在 `8e352a4` 上检查。独立信任根是调用方预先持有的合同和三个包外摘要。任何一个只从待审作业自己提取都不够。版本核对使用已提交的 Git 对象原字节，不采用替代对象、延迟下载或本地未提交替换。所有输入资产均只核对公开声明，不按名称取回。

|对象|来源与复核|
|---|---|
|[区域水平表](../../../04_月球数据/eimmart_region/README.md)|`b7c22a4`。由[旧审查](../R056/README.md)独立重做原序窗口、时钟、方向与所有边和有理数分母，核对既有水平记录。|
|[沿用程序](r63base.py)|先核 `e2068af` 的 R056 公共源码及记录，再由其检查 R041 原始对象和旧基线。使用临时模块别名，退出还原，限单线程。没有执行任一实际发放、成像、交付或评分模块。|
|[影像合同](../../../05_算法代码/aperture_stage/INTERFACE.md)|`4df6458`。原来的 73 个固定依赖移除四个旧影像模块，增加历史查询保留 70 项。新影像四项、发放五项、[解算器](../../../05_算法代码/aperture_pair/INTERFACE.md) `c216e5e` 八项、[机器协议](../../protocols/E022.json)另计，共 88 项。两份新依赖表核 30、10 个摘要和两个上游声明。|
|资产摘要|原双右两景、4 份标签、12 个核和 10 个运行文件，声明须与旧区域清单一致。仅复用材料来源标记 E020，作业和准入必须是 E022。|
|准入|独立重算分组、两臂、两个域的合计、危险数、拒判、失格及首峰与状态一致数。两个域各要求十对中至少九对严格增加、没有减少、新臂每组至少四例且总计至少九例合格。六法不足停止，十法不足则只给六法资格。稀疏相同比例只记录。按外部冻结复核联合摘要、两份臂内摘要及授权内容。|
|预测|按原站名和顺序核作业与整体预测，逐站核本地及封存回执、可选发布副本、NPZ 布局、NPY 类型与上限、全文件及逐数组摘要。检查选峰、拒判、零高位置、原生起行、条带声明、初值、方向、覆盖和共同域。图表字段与读数定义的函数语法树与旧版相同。|

每窗 129 × 129 格，格距 1.5 m，行向南列向东。沿用[分片线性圆盘积分](../R041/discs.py)，点和圆盘支撑分开，直径 5 m。逐窗复算压力节点和 3/6 m 范围。点值容差 $10^{-8}$ m，圆盘及压力值 $10^{-6}$ m，零高行列 $10^{-6}$ px 且取整起行必须完全相同。原 883 帧、3,374 点、5,648 条同帧和 8,179 条跨帧边不变。每类边每轨权重严格为 1/13，拒判也保留全部键及原权重。

**仅交付固定域有点预测的键。** 按公开 `spots.csv` 数据行原序验证唯一的 3,374 个 `local_id`。资格使用复算后的 `bits.fixed_point`，另存 `fixed`、`common6`、`common` 圆盘状态。人工例在有效域边缘以内 1.5 m 仍有点值，直径 5 m 盘则不完整。错用盘资格会漏交。每件资格值为 Python 内置布尔量，拒判整窗全假。核对 [交付合同](../../../04_月球数据/aperture_delivery/CONTRACT.md) `3bca963` 的紧凑有序双列摘要，不用汇总数量代替原序键。

## 二、程序接口

先固定 `review63.contract_sha256()`，本版为 `7537589ef8c380543e3a87b7dbc83f55aebf66d21760af31c9437828b256de8d`。程序复算的来源、资产字典摘要为 `2e16f22ff99e88e99a9fbfddb6b5d7dc62e6e5e243b7f7f375cfc8eaabf4cbd5`、`45d1c55b4983410cea2ba8bce99c9a930f1bd85b17338c327a9fd63c9b88da17`。两者仅用于核对清单，不能替代包外摘要。

接口示意，以下涉及实际预测的调用均未在本次执行。需由有权的总控单独提供授权与承诺。审查期间所有派生物须只读、无并发修改。`published` 可省略，传入时逐字核对独立发布目录。`out` 为明确指定的绝对路径，直属 001…364 和 sealed。每窗只有 maps.npz、pressure.npz、receipt.json。封存与发布目录均只含 364 份编号 JSON 和 prediction.json。

```python
import review63

report, eligible = review63.verify(
    out=out, published=published,
    freeze_raw=freeze_raw, summary_raw=summary_raw,
    freeze_sha256=freeze_pin, job_sha256=job_pin, prediction_sha256=prediction_pin,
)
report_bytes = review63.encode(report)
report_pin = review63.sha(report_bytes)
```

- `freeze_raw` 是外部锁定的 `E022_sources.json` 字节，`summary_raw` 是该锁所绑定的正式人工联合 `summary.json` 字节。三个独立输入分别为冻结文件原字节、规范编码作业和整体 `prediction.json` 的 SHA-256。代码不跟随声明路径。失败抛出异常，不能继续。
- `report` 为 `status=unapproved` 的逐窗审查清单，含作业、预测、文件及回执摘要、原序点键、逐点状态位和资格摘要。数组经完整核对后由回执及文件摘要绑定。`eligible` 为完整布尔字典，传给 `prepared.target(eligible, registration)`。登记的 `gate_sha256` 取联合总报告的原字节 SHA-256，`review_contract_sha256` 取事前固定的合同，`scope` 按报告取 `six` 或 `ten`。登记中另需独立核对的十对材料。
- `review63.target_links(report, eligible, target, report_sha256=report_pin, target_sha256=target_pin)` 仅核对外持目标和报告之间的公共字段、资格、两批计数和范围，返回五个关联字段。它不产生 `accepted`，不发签收。目标中的材料、逐例证据、程序来源与账本摘要由上层独立核实。仅在持久化报告及其承诺、完成独立审批和单次占用后，才可按[交付约定](../../../04_月球数据/aperture_delivery/CONTRACT.md)使用。此模块完全没有原包参数。
- 命令行 `review63.py` 对应 `--out --freeze --summary --freeze-sha256 --job-sha256 --prediction-sha256`，可选 `--published`、`--report` 和 `--eligible`。后两者只写显式的新 JSON 文件。`eligible_sha256` 取原表序列的紧凑二元数组，不是保存的字典文件散列。

## 三、人工演练与限制

由公开水平表及零高定位生成仿射面、虚构摘要与虚构作业，使用本目录自动清理的隔离临时层级，所有字节均经实际文件读取器。每批均含独立发布副本。保留人工类型和 `system=toy` 声明，不能借测试写实际审查或通过正式关联入口。

|人工批次|映射|搜索拒判|初值拒判|数组|有资格的点|有效压力节点|
|---|---:|---:|---:|---:|---:|---:|
|全拒判，模拟仅六法准入|0|182|182|1,456|0|0|
|混合，模拟十法准入|13|182|169|1,976|123|35,547|
|全支持，模拟十法准入|364|0|0|16,016|3,374|975,086|

最大仿射压力盘误差小于 $1.34\times10^{-15}$ m。三批各拒绝八项错目标。混合批另拒绝 165 项错误，包括 116 项重做作业摘要后的来源或资产更改，八项更新回执及相关摘要的畸变，五项目录故障和十五项准入错误。[接口复核](interfaces.py) 仅把固定版本的纯函数用于人工交叉比对。十法配额合格或不足、增加与减少全部 66 种计数组合共 132 例，与发放端相同。空、全、隔行三种布尔掩膜倒序传入后与交付端的原序摘要相同。没有实际执行占用或交付。

不能由这些测试推算实景覆盖率、拒判频率或精度。独立核验只能从保存的格网和声明重算可观测量，无法重建未保存的全量搜索、实际裁剪、遮挡和相机响应。对人工试验只核对受冻结绑定的汇总、摘要和门槛，无法仅凭总表验证抽取、逐例真值、胜负、顺序或是否只耗用一次。任何实际批准仍需核对外部独立证据。

## 四、只复跑替身测试

从工作树根目录，PowerShell 7、py312、NumPy 与 threadpoolctl。测试不接受数据路径，已有记录必须逐字相同。不要在临时目录存续时暂存文件。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$py='D:\conda\miniconda3\Scripts\conda.exe'
Push-Location -LiteralPath '06_实验与结果/reviews/R063'
try {
    foreach ($file in 'exercise.py','interfaces.py') {
        & $py run --no-capture-output -n py312 python -B -X utf8 $file
        if ($LASTEXITCODE -ne 0) { throw $file }
    }
} finally {
    Pop-Location
}
```
