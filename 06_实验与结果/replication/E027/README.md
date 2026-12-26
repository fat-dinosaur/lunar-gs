# E027　四法模拟的开发验收与运行接口

[开发计划](PLAN.md) · [正式协议](../../protocols/E027_实施.md) · [幅度保护理论](../../../05_算法代码/morph_linear/THEORY.md) · [运行](custody27.py) · [预测](predict27.py) · [评分](score27.py) · [组票](ballots27.py) · [测试](test27.py)

## 本次开发验收

基线 c0d6429，登记 2f82ddc，协议 6225711，程序 36cfe52。原协议已在演练前合入，未使用临时占位。只运行原公开四组开发样本和人工夹具，没有执行正式冻结、抽种、准备或其他保管命令。测试创建本目录下的临时目录，结束自动清理。无正式成绩。

|检验|本机结果|
|---|---|
|双目录、两个隔离预测子进程，逐景与全链复算|两次各 48 景、192 行计分、144 份更新。逐景预测字节、阶段清单、四份分数和评分回执全部相同|
|对原 [release.csv](../../../05_算法代码/morph_linear/release.csv) 的校准端点|32 景 × 3 更新法，共 96 条。动作、停步原因、无承诺字段一致。数值最大绝对差约 1.11e−16|
|规定诊断|strict 在名义、中间、压力各 16 景中分别行动 1、0、1 次。开发不判定 H1–H5|
|干预与负例|保持 y 并把第二数组置零，预测字节不变。截断预测、假原因、缺幅度承诺、错下界、错签、额外输入、工作清单替换均被拒绝|
|组票与边界|手造布尔表验证四项保护分开越界、1 mm 等号、同景交集、不能合并不同景、重复键、两组配对净增恰为 8 的情形|
|耗时|两次完整 48 景分别为 29.09 s、27.38 s。另测首景 24.807 s、热运行同景 0.056 s。按一次冷启动加 768 次热计算约 68 s，计入评分与读写后预留约 90–120 s，完整复跑另计。此为开发推算，未实测新批次|

开发预测清单 SHA-256 为 `1e452f43790c0562e41c03c3621906979ca4387d1d157ca003e5a3913a2c7f99`。开发 summary.json 为 `5fd2916f829df383ac90adb8cafc57ed9c49c942836570619d5df60ce53336a7`。这里的预测清单摘要沿链绑定协议及依赖字节。更改任何冻结文件后，应重新进行开发核对，不能沿用旧摘要。协议本次 SHA-256 为 `efd6adc5e0a4bf99ceb8d4f85dd1bb5d3a0d9ffb80169c0c2f9fa10de54d262e`。

在工作树根目录运行下列 PowerShell 7 命令即可独立复核开发证据，不触及保管目录。保持 -I -B -X utf8。应在导入数值库前导入 custody27。预测进程固定 AVX2、MKL_DYNAMIC=FALSE 和单线程，不能保证其他硬件或库版本逐字节相同。

~~~powershell
$C = $env:CONDA_EXE
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
$py = @('run','--no-capture-output','-n','py312','python','-I','-B','-X','utf8','-u')
$E = '06_实验与结果/replication/E027'
& $C @py "$E/test27.py"
if ($LASTEXITCODE) { throw 'E027 development check failed' }
~~~

## 总控运行接口

主入口为 `custody27.py TASK`，使用上述解释器参数。下表列出操作语义，正式各步由总控按协议逐步核对，不能一键连续执行。根目录相对位置为 local/external/E027。正式工作区与旧批次分离。生成器直接复用 E026 的 inputs 和 stream_id，保持 E025 内部流定义。E027 独立主种承诺域为 E027/seed/v1 加零字节。冻结覆盖协议、计划、形态理论、预测与保管和评分实现、使用的上游源码、开发测试及对照。开发测试只在内存计算开发依赖摘要，不生成正式 freeze.json。

|TASK|作用与下一步核验|
|---|---|
|dev|按原接口在独立开发目录重演。开发验收建议直接用上面的 test27.py|
|freeze|写入本包 freeze.json，确认公开冻结原字节与环境|
|draw|一次性独占新建 held/master.bin，生成 formal/commitment.json|
|prepare|验证公开承诺，写 formal/input.json 及按输入散列排序的 work/in|
|solve|验证输入承诺及固定分母，在 work/code 仅复制 17 件预测依赖，隔离运行后写 formal/prediction.json|
|release|重新核对所有阶段原字节、工作清单及逐个输入输出散列，写 formal/reveal.json|
|score|核验已公开披露和重新生成的真形映射，生成 formal/scores 下的文件|
|replay|按已公开的冻结、承诺、输入、预测和披露，在独立 replay 目录重演。程序接口为 custody27.replay(新目录的 Path, False)|

每一阶段需按协议确认其上一阶段的清单已原字节发布在本包同名路径。程序检查本地公开副本与本次运行链，不代替远端确认，也不执行提交或推送。主种一旦创建不得重抽。中断或摘要冲突保留已有材料查因。评分产物为 scenes.csv、weights.csv、trials.csv、summary.json 与绑定预测清单和四份评分的 receipt.json。

## 计分字段与解释

- 数组按 plane、full、signed、strict 顺序拼接为小端 float64，再附规范 JSON 回执。三种更新的基准逐字节核对。每景输入仍绑定 y 与第二扰动数组，模型只接收 y。full 与新法可有不同的校准区间，signed 和 strict 的区间、候选斜率、波列和能量元数据须一致。plane 无行动、区间或保护声明。full 的 why 根据是否行动标为 moved 或 risk，另两法保留原 API 的 moved、risk、alignment、gap。
- 以 plane 为同景基准，gain_h、gain_d 分别为整景两损失改善，单位平方米。B_gain_m 为 B 的有符号增量，amp_gain_m 为幅度绝对误差的下降量，均以米计。B_worse、amp_abs_worse 与 B_gap、amp_gap 使用 1e−10 米容差。旧字段 amp_worse 是幅度偏差平方恶化超过 1e−8 平方米，strict 字段仍为 E026 同形严格衰减标志，与方法名 strict 区分。
- 原接口的 signed 行动不承诺幅度绝对误差下降，amp_gain_lb_m 与 amp_gap 留空。signed 停步按原 API 记录恒等零界。strict 停步的四个界全为零。full 只报告两个整景界。分层的下界可用数量另以 _n 结尾，未覆盖全分母的下界不报全体平均。1 mm 数量只统计明确满足界的景，结合声明数解读。实际改善不能替代事前下界。
- H1 只看压力四景 strict，组内任意一景有四项退步之一或保护缺口之一即为失败。仅 H1 使用统计区间。H2–H5 只看中间、压力非平地六景。same 先在同一景取整景、中央、形态交集。H2、H5 的 1 mm 下界与整景有效也必须在同一景成立。summary.json 的 pairs.H4、pairs.H5 分别给出 gained、lost、tied 组号和 ties、net，组号从 0 开始。所有汇总保留停步。没有按更新子集重新解释概率保证。
